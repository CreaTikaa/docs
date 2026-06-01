# Documentation & Explications LLM
### Pourquoi llama.cpp ?

[llama.cpp](https://github.com/ggerganov/llama.cpp) a été choisi pour les raisons suivantes :

- **Inférence CPU pure** : fonctionne sans GPU sur le hardware disponible (Intel i7-1365U, 16 Go RAM)
- **Format GGUF avec quantisation** : permet de faire tourner un modèle 14B en ~9 Go avec Q4_K_M, dans la RAM disponible (+ Donne des options comme Flash Attention pour améliorer la performance)
- **API simple** (`/v1/chat/completions`) : intégration directe sans dépendance supplémentaire
- **Cache de contexte** (`--cache-prompt`) : le system prompt statique (~673 tokens) n'est évalué qu'une seule fois par session, tous les appels suivants ne ré-évaluent que le message utilisateur (~150 tokens), réduisant le temps de prefill de ×5 à partir du 2e appel (type de cache : q8)
- **Template Jinja natif** avec support de `chat_template_kwargs` pour désactiver le mode thinking de Qwen3 sans modifier le modèle
> En résumé, pour des raisons de performances. Bien que pour la simplicité il faut privilégier Ollama.

### Commande de lancement recommandée

```bash
./build/bin/llama-server \
  -m /chemin/vers/Qwen3-14B.Q4_K_M.gguf \
  -t 10 \
  -c 4096 \
  -np 1 \
  -fa on \
  --host 0.0.0.0 \
  --port 8080 \
  --no-mmap \
  --jinja \
  --cache-type-k q8_0 \
  --cache-type-v q8_0
```

**Explication des paramètres :**

| Paramètre | Valeur | Explication |
|---|---|---|
| `-t 10` | 10 threads | Avec notre CPU i7 1365U, 10 threads évitent le thermal throttling qui apparaît à 12 threads en usage prolongé et laisse 2 threads pour que l'OS tourne |
| `-c 4096` | 4096 tokens | Le contexte total. Le prompt fait ~900 tokens (system 673 + user ~200) ; 4096 laisse une marge confortable |
| `-np 1` | 1 slot | Usage séquentiel, plusieurs slots fragmentent le KV cache sans bénéfice |
| `-fa on` | Flash Attention | Réduit la consommation mémoire du KV cache et accélère légèrement le prefill |
| `--no-mmap` | --- | Charge le modèle entièrement en RAM au démarrage, évite les page faults pendant l'inférence |
| `--jinja` | --- | Active le template de chat Jinja natif de Qwen3, requis pour `chat_template_kwargs` |
| `--cache-type-k q8_0` | --- | Quantise les clés du KV cache en 8 bits, divise l'utilisation mémoire du cache par ~2 avec perte de précision négligeable |
| `--cache-type-v q8_0` | ---| Idem pour les valeurs du KV cache |

> **Note sur `-t` :** contre-intuitivement, réduire les threads de 12 à 10 sur un i7-1365U améliore les performances sur la durée d'un rapport complet. À 12 threads, la puissance thermique (15W TDP) est atteinte dès le 3e ou 4e appel et le CPU descend en fréquence (+30% de latence par token observé). 10 threads maintiennent la fréquence boost sur toute la durée du traitement.

### Pourquoi Qwen3-14B ?

Qwen3-14B a été retenu après tests comparatifs sur des rapports réels Advens/Tessi :

- **Précision de mapping VulnDB** : supérieure aux modèles 7-9B sur les cas ambigus (JWT → `weak-crypto` vs `broken-authentication`, composants obsolètes → `outdated-software-version` vs `library-hijacking`)
- **Compréhension du français** : capable de traiter les titres en français sans traduction préalable
- **Mode thinking** : le raisonnement interne améliore la précision sur les cas limites, désactivable via `chat_template_kwargs: {"enable_thinking": false}` pour les cas simples
- **Quantisation Q4_K_M** : 14B paramètres en ~9 Go, tient en RAM sur 16 Go avec le système d'exploitation (Explications en détails plus bas dans ce document)

### Benchmarks

> Tableau à compléter manuellement après mes tests.

| Modèle | Vitesse (tok/s) | Précision | Taille | Hardware requis |
|---|---|---|---|---|
| Qwen3-14B Q4_K_M | ~3-6 tok/s | ~90% | ~9 Go | CPU-only 16+ Gb |
| Mistral-7b_q4_K_M | | ~40% | ~5 Go | CPU-Only ~12-16 Gb |
| Qwen3.5-9B_Q4_K_M | | | ~5 Go| CPU-Only 16-16+ Gb |
| gpt-oss-20b | X | X | ~11 Go| +32 GB |

## Paramétrages `llama.cpp` et LLM 

### Optimisation via le Cache KV (Key-Value)

Le cache KV est une technique d'optimisation centrale pour l'inférence des LLMs. Pendant la génération d'un texte, le modèle calcule des représentations vectorielles (vecteurs clés et valeurs) pour chaque mot/token. Sans optimisation, ces calculs seraient répétés à chaque nouvelle étape, ce qui est inefficace. Le cache KV stocke ces paires `(K, V)` pour tous les tokens déjà générés, permettant au modèle d'éviter de recalculer ces états et de se concentrer uniquement sur le prochain token à générer, ce qui accélère considérablement le processus.

Dans le cadre de ce projet, le cache KV est utile pour : 

*   **Mise en cache du contexte statique :** Comme mentionné précédemment, l'utilisation d'un `system` prompt constant est une exploitation directe de cette fonctionnalité. Lors du premier appel, `llama.cpp` calcule et met en cache les états pour le contexte initial. Dans les appels suivants, où seul le `user` prompt (la demande de mapping) change, le contexte statique est instantanément réappliqué depuis le cache, réduisant ainsi la charge de calcul et la latence. La première requête sera donc toujours plus lente. (le lancement "warm up")
*   **Impact sur la latence :** Après le warm-up, la latence des appels devient très stable et faible. La longueur du prompt utilisateur n'affecte que marginalement la performance, car le coût dominant est celui du traitement du contexte statique, qui est déjà en cache. La gestion du cache est transparente pour le script Python grâce à la couche d'abstraction fournie par `llama-cpp-python`.

### Température & Seed


*   **Température à 0 :** Le paramètre `temperature` est réglé à `0`. Dans les modèles de langage, la température contrôle la "créativité" ou le hasard de la génération. Une température élevée (ex: >0.7) favorise des réponses moins probables, conduisant à des résultats divers mais imprévisibles. Une température de `0` force le modèle à sélectionner toujours le token avec la probabilité la plus élevée, garantissant ainsi un résultat unique et reproductible pour un prompt donné en évitant l'hallucination au maximum.
*   **Graine Fixe (`seed`) :** Un `seed` aléatoire est défini à une valeur constante (par exemple, `42`). Bien que la température soit à zéro, le `seed` garantit que même si le modèle avait des choix égaux, le processus de randomisation serait toujours le même, renforçant la reproductibilité.  


## Informations générales sur les LLMs locaux

```text
Qwen3-14B-Q4_K_M.gguf
```
Dans ce nom, chaque information est cruciale.  

**Qwen3** = Le nom du modèle, développé par Alibaba, dans sa version `3`.  
**14B** = La taille du modèle  
**Q4** = Son niveau de quantification  
**K_M** = Sa méthode de quantification   
**.gguf** = GGML Unified Format. C'est un format binaire conçu spécifiquement pour l'écosystème llama.cpp et l'inférence avec un objectif de portabilité et de performances.

> [!NOTE]
> La quantification est le processus qui consiste à réduire la précision d’un signal numérique, généralement d’un format de haute précision à un format de plus faible précision. Cette technique est largement utilisée dans divers domaines, notamment le traitement des signaux, la compression des données et le machine learning.

Les informations qui nous sont données dans le nom d'un modèle nous permettent d'évaluer : Son utilisation de la mémoire, sa vitesse, ses pré-requis hardware et sa qualité global.

### 1. Le "B" : Les paramètres

Ici, cette lettre signifie **Billions**, en parlant du nombre de paramètres disponible.

Les nombres de paramètres les plus courants sont par exemple : 

| Modèle | Paramètres approximatifs |
| ----- | ---------------------- |
| 7B    | 7 billion              |
| 9B    | 9 billion              |
| 14B   | 14 billion             |
| 32B   | 32 billion             |
| 70B   | 70 billion             |
| 120B   | 120 billion             |  
  
Globalement, + de paramètres veut dire + de connaissances, et donc un meilleur raisonnement. Mais cela à aussi un prix, étant donné que ça monte drastiquement l'usage de la RAM, la latence, et les pré-requis hardware pour un tel modèle. (Par exemple, n'essayez pas de lancer un modèle a 200B sur votre ordinateur personnel)

### 2. Le "Q" : La quantification

La quantification, ou "quantization" en anglais, est une méthode qui vise à réduire la précision des nombres flottants utilisés dans les paramètres des réseaux de neurones profond. En effet, ces architectures représentent la base des LLM, or ils sont souvent entraînés et exécutés en utilisant des nombres flottants à haute précision, généralement sur 32 bits (FP32) ou 64 bits (FP64).

En utilisant différentes méthodes de quantization, il est donc possible d'optimiser la consommation mémoire GPU de ces réseaux de neurones en convertissant les paramètres vers des nombres encodés sur un plus faible nombre de bits, sur 16 bits (FP16), en BrainFloat 16 bits (BF16), voire même directement en nombres entiers à 8 bits (INT8).

Plus la quantification est elevé, moins il y a de compression, donc plus le modèle sera performant (dans le sens des conaissances et du raisonnement), à l'inverse, plus c'est bas, donc compressé, plus le modèle perd en qualité.

L'avantage de la quantification est qu'il est possible de faire tourner des gros modèles qui serait normalement impossible de lancer avec notre hardware de façon convenable, sans devoir faire exploser la banque à coup de RAM et d'espace disque en plus.

Les quantifications les plus utilisés sont les suivantes :

| Quantization | Niveau de compression           |
| ------------ | --------------------------- |
| Q2           | Très agressive |
| Q3           | Lourde           |
| Q4           | Bien équilibré        |
| Q5           | Peu, bonne qualité                |
| Q6           | Très peu, très bonne qualité         |
| Q8           | Quasiment aucune, excellente qualité           |

> [!NOTE]
> Pour voir plus de types de quantifications sur les modèles `GGUF`: https://huggingface.co/docs/hub/gguf

Quand on parle de qualité, c'est évidemment par rapport au modèle de base.

Si vous souhaitez en apprendre plus sur la quantification, IBM a un peu de lecture pour vous : https://www.ibm.com/fr-fr/think/topics/quantization

### 3. Le "K_M" : La stratégie

Dans ce contexte, `K_M` sont des paramétrages/stratégies de quantification GGUF.

Par example:

```text
Q4_K_M
```
Signifie : 

| Composant | Signification                     |
| --------- | --------------------------- |
| Q4        | 4-bit quantization          |
| K         | Méthode de quantification K-quant |
| M         | Medium              |


### 3.1 Quantification K-Quant   

La plupart des modèles GGUF modernes utilise cectte méthode, c'est le standard pour des modèles lancés via llama.cpp.

Variants : 

`Q4_K_S`  
`S` = Small  
-> Inference plus rapide, qualité plus basse, moins d'utilisation mémoire

`Q4_K_M`  
`M` = Medium  
-> Qualité équilibrée, usage de RAM équilibré, très bon compropis pour de l'inférence CPU-only.

`Q4_K_L`  
`L` = Large  
-> Plus lent, usage de RAM plus elevée, meilleur qualité.


### 3.2 Quantification IQ

De nouveaux formats comme `IQ2`, `IQ3` ou `IQ4` commencent de plus en plus à être utilisé. Ils utilisent une méthode de quantification plus avancé, **l'Importance Matrix**. 

Cette méthode de quantification permet de réduire drastiquement l'usage de la RAM, tout en gardant une qualité très correct.  
Cependant, cette méthode est encore nouvelle, donc expérimentale. Ce type de quantification n'est pas optimal pour un CPU, et utilisé un type comme celui la pour ce projet pourrait provoquer un manque de stabilité dans le projet.

Cependant dans le futur il serait possible d'imaginer un changement du modèle utilisé sur un `IQ4`.

## Pourquoi ne pas avoir choisi un autre modèle ?


Les contraintes de notre environnement actuel : 
- CPU-only inference
- CUDA Acceleration pas disponible
- Doit tourner sur 16GB de RAM maximum sans être excessivement lent

### Pourquoi pas un modèle plus large ? (20b par exemple)

Des modèles avec 20B paramètres ont été testé dans l'environnement pour des questions de précisions (comme gpt-oss-20b), cependant, ils n'est pas possible de les faire tourner sans tomber sur des méthodes de quantification très aggressives qui réduisent énormément la qualité du modèle.  
Le but principal de ce projet étant la précision, cela ne faisait pas de sens de garder un aussi gros modèle avec de si mauvaises performances pour ce qu'il pouvait produire.

`Qwen3` à été choisi pour sa stabilité, sa grande communauté et donc documentation, son accès très simple et open-source et son raisonnement qui correspond parfaitement à la tâche demandé.

La quantification `Q4_K_M` à été choisi car c'est le meilleur compromis entre vitesse et qualité, le modèle peut tourner sous 16GB de RAM, seulement sur le CPU tout en étant très précis sur la quasi totalité des vulnérabilités qui lui seront envoyés. Une quantification plus agressive aurait réduit les délais de réponse mais fait perdre en qualité, tandis qu'une quantification plus souple aurait rallongé les délais et depassé nos contraintes de coeurs CPU et de RAM.  

De plus des modèles `GGUF` déjà prêt au téléchargement et régulièrement mis à jour et possédant de multiples fine-tunes sont disponible sur internet, ce qui rend le déploiement de ce modèle particulièrement simple et pratique.
