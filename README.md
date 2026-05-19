# TP : Réseau de Neurones Convolutifs (CNN) — Chien vs Chat

## Description

Ce projet implémente un réseau de neurones convolutif (CNN) capable de classifier des images de chiens et de chats. Il est réalisé sur **Google Colab** avec GPU T4 et le dataset stocké sur **Google Drive**.

---

## Structure du dataset

```
TP2_CNN/
├── training_set/
│   ├── cats/             → 4000 images de chats (entraînement)
│   └── dogs/             → 4016 images de chiens (entraînement)
├── test_set/
│   ├── cats/             → 1000 images de chats (test)
│   └── dogs/             → 1007 images de chiens (test)
└── single_prediction/
    ├── cat_or_dog_1.jpg
    ├── cat_or_dog_2.jpg
    └── cat_or_dog_3.jpg
```

> Le notebook `CNN_ReconnaissanceImage.ipynb` est le seul fichier du projet, hébergé sur Google Colab et connecté au dataset via Google Drive.

---

## Installation

### En local (PC puissant recommandé)

**1. Cloner ou télécharger le projet**
```bash
git clone https://github.com/ton-repo/CNN.git
cd CNN
```

**2. Créer un environnement virtuel**
```bash
python -m venv env
source env/bin/activate        # Linux / Mac
env\Scripts\activate           # Windows
```

**3. Installer les dépendances**
```bash
pip install -r requirements.txt
```

**4. Si vous avez un GPU NVIDIA**, remplacez dans `requirements.txt` :
```bash
# Remplacer :
tensorflow==2.19.0
# Par :
tensorflow[and-cuda]==2.19.0
```

**5. Lancer Jupyter Notebook**
```bash
jupyter notebook CNN_ReconnaissanceImage.ipynb
```

> ⚠️ Sans GPU, l'entraînement sera lent. Dans ce cas, Google Colab (GPU T4 gratuit) est recommandé.

### Sur Google Colab (recommandé sans GPU)

1. Uploader le notebook sur [colab.research.google.com](https://colab.research.google.com)
2. Activer le GPU : `Runtime → Change runtime type → T4 GPU`
3. Placer le dataset dans `Mon Drive/CNN/`
4. Exécuter les cellules dans l'ordre

---

## Prérequis

- Compte Google avec Google Drive
- Google Colab (gratuit)
- GPU T4 activé dans Colab : `Runtime → Change runtime type → T4 GPU`

---

## Technologies utilisées

| Outil | Version |
|---|---|
| Python | 3.12 |
| TensorFlow / Keras | 2.19.0 |
| NumPy | - |
| Matplotlib | - |
| Google Colab | GPU T4 |

---

## Architecture du CNN

```
Input (64x64x3)
     ↓
Conv2D (32 filtres, 3x3, ReLU)
     ↓
MaxPooling2D (2x2)
     ↓
Conv2D (32 filtres, 3x3, ReLU)
     ↓
MaxPooling2D (2x2)
     ↓
Flatten
     ↓
Dense (128 neurones, ReLU)   ← Full Connection
     ↓
Dense (1 neurone, Sigmoid)   ← Sortie : 0=Chat / 1=Chien
```

---

## Étapes du notebook

| Étape | Description |
|---|---|
| 1 | Vérification du GPU T4 |
| 2 | Montage du Google Drive |
| 3 | Vérification de la structure du dataset |
| 4 | Import des librairies Keras |
| 5 | Construction du CNN |
| 6 | Pré-traitement et augmentation des images |
| 7 | Entraînement du modèle (10 époques) |
| 8 | Prédiction sur les images du dossier `single_prediction` |

---

## Pré-traitement des images

### Données d'entraînement (avec augmentation)
- **Rescale** : normalisation des pixels [0,255] → [0,1]
- **Shear range** : cisaillement aléatoire (0.2)
- **Zoom range** : zoom aléatoire (0.2)
- **Horizontal flip** : retournement horizontal aléatoire

### Données de test
- **Rescale uniquement** : normalisation des pixels [0,255] → [0,1]

---

## Paramètres d'entraînement

| Paramètre | Valeur |
|---|---|
| Optimizer | Adam |
| Loss | Binary Crossentropy |
| Metric | Accuracy |
| Epochs | 10 |
| Batch size | 32 |
| Steps per epoch | 100 |
| Validation steps | 50 |

---

## Résultats de l'entraînement

| Époque | Train Accuracy | Val Accuracy | Train Loss | Val Loss |
|---|---|---|---|---|
| 1  | 61.5% | 65.6% | 0.6636 | 0.6305 |
| 2  | 66.1% | 67.3% | 0.6231 | 0.6150 |
| 3  | 66.9% | 70.4% | 0.6164 | 0.5863 |
| 4  | 69.2% | 72.6% | 0.5968 | 0.5577 |
| 5  | 70.4% | 70.7% | 0.5749 | 0.5757 |
| 6  | 71.1% | 72.7% | 0.5755 | 0.5508 |
| 7  | 72.9% | 72.1% | 0.5389 | 0.5526 |
| 8  | 74.8% | 67.1% | 0.5242 | 0.6294 |
| 9  | 74.1% | 74.5% | 0.5317 | 0.5265 |
| 10 | 74.7% | 70.4% | 0.5092 | 0.5965 |

**Accuracy finale (train) : ~74.7%**
**Meilleure Val Accuracy : ~74.5% (époque 9)**

---

## Résultats des prédictions

| Image | Prédiction |
|---|---|
| cat_or_dog_1.jpg | Chien 🐶 |
| cat_or_dog_2.jpg | Chat 🐱 |
| cat_or_dog_3.jpg | Chat 🐱 |

---

## Rôle des couches

| Couche | Rôle |
|---|---|
| `Conv2D` | Détecte les features : contours, textures, formes |
| `MaxPooling2D` | Réduit la taille des feature maps, garde l'essentiel |
| `Flatten` | Transforme les feature maps 2D en vecteur 1D |
| `Dense (128)` | Couche fully connected — apprend les combinaisons de features |
| `Dense (1)` | Couche de sortie — prédit chien (1) ou chat (0) |

---

## Améliorations prévues

- [ ] Correction du warning `input_shape` → utiliser `Input(shape=...)`
- [ ] Correction du warning `ran out of data` → ajouter `.repeat()`
- [ ] Ajout de couches `Dropout` pour réduire l'overfitting
- [ ] Séparation test / validation (50-50)
- [ ] Visualisation des courbes accuracy/loss
- [ ] Modèle amélioré inspiré d'AlexNet

---

## Auteur

TP réalisé dans le cadre du cours de Deep Learning.