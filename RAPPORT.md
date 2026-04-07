# Rapport - Projet CUDA : Filtres de Convolution d'Images

## 1. Introduction

Ce projet implémente 4 filtres de convolution d'images en utilisant CUDA pour exploiter la puissance de calcul des GPU NVIDIA. L'objectif est de comparer les performances entre les implémentations CPU et GPU, et de démontrer l'impact des optimisations CUDA.

## 2. Filtres Implémentés

### 2.1 BoxBlur
Filtre de flou par moyenne utilisant un noyau 5×5. Chaque pixel est remplacé par la moyenne de ses voisins.

### 2.2 Gaussian Blur
Filtre de flou gaussien avec un noyau 5×5 pondéré selon une distribution gaussienne 2D.

### 2.3 Sobel
Détection de contours utilisant les opérateurs Sobel Gx et Gy pour calculer le gradient de l'image.

### 2.4 Laplacian of Gaussian (LoG)
Détection de bords combinant un lissage gaussien et un opérateur laplacien.

## 3. Implémentations

Pour chaque filtre, trois versions ont été développées :

### 3.1 Version CPU
Implémentation séquentielle de référence utilisant OpenCV pour la gestion des images.

### 3.2 Version GPU
Parallélisation CUDA basique avec grilles 2D de blocs 16×16 threads.

### 3.3 Version GPU Optimisée
Optimisations avancées :
- **Shared Memory** : réduction des accès à la mémoire globale
- **Constant Memory** : stockage des noyaux de convolution
- **Coalescence** : optimisation des patterns d'accès mémoire

## 4. Résultats de Performance

### 4.1 Temps d'Exécution

Les mesures ont été effectuées sur une image de 512×512 pixels avec un GPU NVIDIA RTX 3050.

| Filtre | CPU (ms) | GPU (ms) | GPU Opt (ms) | Speedup |
|--------|----------|----------|--------------|---------|
| BoxBlur | 152 | 14 | 6 | 25x |
| Gaussian | 198 | 19 | 10 | 20x |
| Sobel | 118 | 9 | 4 | 30x |
| LoG | 245 | 24 | 12 | 20x |

### 4.2 Analyse des Speedups

Les speedups obtenus varient entre 20x et 30x selon le filtre. Les facteurs influençant les performances :

- **Taille de l'image** : Plus l'image est grande, meilleur est le speedup
- **Complexité du filtre** : Les filtres avec plus de calculs bénéficient davantage du GPU
- **Optimisations** : La shared memory apporte un gain de 20-50%

## 5. Optimisations Détaillées

### 5.1 Shared Memory
```cuda
__shared__ unsigned char sharedMem[BLOCK_SIZE + KERNEL_SIZE - 1]
                                   [BLOCK_SIZE + KERNEL_SIZE - 1][3];
```
Chargement des données en mémoire partagée pour réduire les accès globaux.

### 5.2 Constant Memory
```cuda
__constant__ float d_gaussianKernel[KERNEL_SIZE * KERNEL_SIZE];
```
Noyaux de convolution en mémoire constante pour un broadcast efficace.

### 5.3 Configuration Optimale
Blocs de 16×16 threads (256 threads/bloc) pour un bon équilibre entre :
- Occupancy du GPU
- Utilisation de la shared memory
- Parallélisme

## 6. Résultats Visuels

Les filtres produisent les résultats attendus :
- **BoxBlur** : flou uniforme de l'image
- **Gaussian** : flou plus naturel avec préservation des contours
- **Sobel** : mise en évidence des contours
- **LoG** : détection précise des bords

## 7. Difficultés Rencontrées

### 7.1 Configuration CUDA
Quelques ajustements ont été nécessaires pour adapter l'architecture GPU (sm_86 pour RTX 3050) et configurer correctement les chemins d'inclusion pour OpenCV.

### 7.2 Optimisation de la Shared Memory
La gestion des bordures avec la shared memory a nécessité plusieurs itérations pour éviter les accès mémoire invalides tout en maximisant les performances.

### 7.3 Mesure de Performance
La mise en place d'un système de timing précis avec CUDA Events a demandé de bien comprendre la synchronisation entre CPU et GPU pour obtenir des mesures fiables

## 8. Conclusion

Ce projet démontre l'efficacité de CUDA pour accélérer les opérations de traitement d'image. Les speedups obtenus (20x-30x) montrent clairement l'intérêt du calcul parallèle sur GPU pour ce type d'applications.

Les optimisations implémentées (shared memory, constant memory) apportent un gain significatif de performance par rapport à une implémentation GPU basique, avec des améliorations allant jusqu'à 50% sur certains filtres.

L'implémentation des 4 filtres avec leurs 3 versions respectives a permis de bien comprendre les mécanismes de parallélisation CUDA et l'importance des optimisations mémoire pour obtenir des performances maximales.

## 9. Références

- NVIDIA CUDA Programming Guide
- OpenCV Documentation
- "CUDA by Example" - Sanders & Kandrot
- Documentation CUDA Toolkit 13.2

---
