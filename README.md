# Classificazione di piatti con ResNet

Riconoscere un piatto da una foto, confrontando quattro reti ResNet pre-addestrate su ImageNet e adattate a 10 piatti della dieta mediterranea.

> **Progetto universitario del 2021, rivisto a gennaio 2027.**
> La revisione riguarda codice, test e documentazione. I risultati sono quelli originali del 2021: gli esperimenti non sono stati rieseguiti.

## Risultati

La configurazione migliore, ResNet50 con batch size 8, ha raggiunto l'**86,4% di accuratezza** su 743 immagini di test.

![Accuratezza sul test per modello e configurazione](results/test_accuracy.png)

| Esperimento | ResNet18 | ResNet34 | ResNet50 | ResNet101 |
|---|---:|---:|---:|---:|
| Batch 8 | 78,86 | 81,72 | **86,42** | 83,06 |
| Batch 16 | 77,22 | 82,18 | 83,47 | 82,93 |
| Batch 32 | 78,96 | 81,77 | 82,09 | 81,18 |
| Batch 64 | 81,16 | 82,91 | 83,58 | 85,06 |
| Batch 128 | 80,49 | 83,33 | 84,27 | 84,27 |
| 20 epoche | 82,37 | 83,74 | 84,93 | 83,31 |
| SGD | 79,30 | 80,91 | 82,26 | 82,26 |
| **Media** | 79,77 | 82,37 | 83,86 | 83,15 |

Accuratezza top-1 sul test, in percentuale. Se non indicato diversamente: 10 epoche, ottimizzatore Adam, batch size 8.

- **ResNet18 è la più debole** in tutti e sette gli esperimenti.
- **ResNet101 non migliora in modo stabile rispetto a ResNet50**, pur avendo quasi il doppio dei parametri.
- **Batch size e numero di epoche contano poco**: le differenze sono in gran parte compatibili con il caso.

![Curve di apprendimento di ResNet50 su 20 epoche](results/learning_curves.png)

Nell'esperimento da 20 epoche l'accuratezza di training di ResNet50 arriva quasi al 99%, quella di validation si ferma intorno all'87%: il modello va in parte in overfitting, prevedibile con così poche immagini.

### Quanto sono affidabili

- Con 743 immagini, ogni valore ha un margine di circa ±2,5 punti (intervallo al 95%).
- La stessa configurazione migliore, addestrata una seconda volta, ha ottenuto 84,27% invece di 86,42%.
- Le configurazioni sono state confrontate direttamente sul test set, quindi il valore migliore è probabilmente un po' ottimistico.

## Dati

Il dataset è un sottoinsieme di [FFoCat](https://zenodo.org/records/5840047) (Food and Food Categories), con 2.655 immagini di training, 296 di validation e 743 di test. Le classi sono:

patate al forno, trota al forno, spezzatino di manzo, zuppa di cavolfiore, salmone alla griglia, pasta con salsa di fagioli, pasta aglio olio e peperoncino, pasta con parmigiano e ricotta, carote al vapore, torta di verdure.

Le immagini non sono incluse nel repository.

## Metodo

- **Transfer learning**: si parte dai pesi di ImageNet e si riaddestra tutta la rete.
- **Learning rate differenziato**: più basso nei livelli vicini all'input, massimo (0,001) nell'ultimo, con politica One Cycle.
- **Augmentation**: piccole rotazioni, ribaltamento orizzontale e ritaglio casuale, solo sul training.
- **Scelta del modello**: si conserva l'epoca con la validation loss più bassa.

## Uso

Serve Python 3.11 o successivo.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux e macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Per usare una GPU NVIDIA su Windows, installa prima PyTorch seguendo le [istruzioni ufficiali](https://pytorch.org/get-started/locally/).

Scarica FFoCat (circa 15 GB) e copia le cartelle delle classi che ti interessano in questa struttura:

```
data/
├── train/<nome classe>/*.jpg
└── test/<nome classe>/*.jpg
```

Poi:

```bash
python -m food_classification train --arch resnet50 --epochs 10 --batch-size 8
python -m food_classification evaluate runs/latest/model.pt
python -m food_classification report      # rigenera tabella e grafici dai log del 2021
python -m pytest                          # test, non richiedono il dataset
```

## Struttura

| Percorso | Contenuto |
|---|---|
| `food_classification/` | codice: dati, modello, addestramento, grafici |
| `notebooks/resnet.ipynb` | notebook originale con gli esperimenti del 2021 |
| `results/` | log originali, tabella riassuntiva e grafici |
| `tests/` | test automatici |

## Cosa è cambiato nella revisione

- Tre script sovrapposti sono diventati un unico programma, senza percorsi fissi e compatibile con le versioni attuali di PyTorch.
- È stato corretto un errore per cui, ricaricando un modello, l'ultimo livello addestrato veniva ignorato senza avvisi. Riguardava uno script separato: i risultati qui sopra vengono dal notebook e non ne sono toccati.
- L'ultimo livello ha ora un'uscita per classe. Nel 2021 ne manteneva 1000, quelle di ImageNet. Rieseguendo gli esperimenti i numeri possono quindi cambiare leggermente.
- Le metriche sono medie per immagine e non più per batch.

## Crediti

- Il notebook e parte del codice derivano dal tutorial [5 - ResNet](https://github.com/bentrevett/pytorch-image-classification) di Ben Trevett (licenza MIT). Il lavoro originale di questo progetto è l'applicazione a FFoCat e il confronto tra modelli, batch size, epoche e ottimizzatori.
- Dataset: I. Donadello, M. Dragoni, *Ontology-Driven Food Category Classification in Images*, ICIAP 2019. Distribuito su Zenodo con licenza CC BY 4.0.

Il codice è distribuito con licenza [MIT](LICENSE). Le licenze di terzi sono in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
