# Autoencodeur convolutif – Fashion MNIST

TP 1.1 du cours *Introduction to Deep Generative Models* : un autoencodeur convolutif en **PyTorch** qui compresse les images de Fashion MNIST dans un espace latent en **2 dimensions**, puis les reconstruit et en génère de nouvelles.

📓 Notebook : [`Brosset_TP_1_1_AE.ipynb`](Brosset_TP_1_1_AE.ipynb)

## Modèle

- **Encodeur** : 3 convolutions (1→32→64→128 canaux, stride 2), image 32×32 → 128×4×4, puis couche linéaire vers l'espace latent (N = 2)
- **Décodeur** : couche linéaire, puis 3 convolutions transposées (128→64→32→1), sortie sigmoïde
- **Entraînement** : Adam (lr = 1e-4), perte MSE, 8 époques, batch de 64

## Résultats

**Courbe d'apprentissage**

![Training loss](images/training_loss.png)

**Reconstructions** (en haut : originales, en bas : reconstruites)

![Reconstructions](images/reconstructions.png)

**Espace latent 2D** : les pantalons, les bottines et les chaussures forment des groupes bien séparés ; les hauts (T-shirt, chemise, pull, manteau) se chevauchent.

![Latent space](images/latent_space.png)

**Génération** à partir de points tirés au hasard dans l'espace latent

![Generated samples](images/generated_samples.png)

**Génération ciblée** : des points autour de (50, 50) donnent des pantalons

![Generated trousers](images/generated_trousers.png)

## Lancer le notebook

Ouvrir `Brosset_TP_1_1_AE.ipynb` dans [Google Colab](https://colab.research.google.com/) (GPU conseillé). Le jeu de données est téléchargé automatiquement par `torchvision`.