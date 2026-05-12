# Food Image Classifier

A deep learning web app that classifies food from images and estimates calories per serving.

> Upload a photo of food → get the name + estimated calories

## Demo

[Live Demo on Hugging Face](https://huggingface.co/spaces/BoTahex/food-image-classifier)

---

## How It Works

1. ResNet50 pretrained on ImageNet is fine-tuned on the Food-101 dataset (101,000 images across 101 categories)
2. Transfer learning — early layers are frozen, last block + classification head are retrained
3. The model is served through a web app where users upload food images
4. Returns top-5 predictions with confidence scores and calorie estimates

---

## Project Structure

```
├── notebooks/
│   └── food-image-classifier.ipynb   # Full training pipeline (run on Kaggle)
├── app/
│   └── app.py                        # Gradio web app
├── models/
│   └── food_classifier_resnet50.pth  # Trained weights (not in repo)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy | ~80% |
| Train Accuracy | ~90% |
| Classes | 101 |
| Total Images | 101,000 |
| Epochs | 10 |

---

## Model Details

| Property | Value |
|----------|-------|
| Architecture | ResNet50 |
| Pretrained On | ImageNet |
| Fine-tuned On | Food-101 (101K images, 101 classes) |
| Input Size | 224 x 224 |
| Trainable Params | ~15.2M (64%) |
| Hardware | Kaggle GPU (T4) |

### Training
- Optimizer: Adam (lr=1e-4 for pretrained, lr=1e-3 for new layers)
- Scheduler: ReduceLROnPlateau
- Data Augmentation: random crop, horizontal flip, rotation, color jitter
- Dropout: 0.4

---

## How to Run Locally

```bash
git clone https://github.com/ahmedamr022/Food-Classification.git
cd Food-Image-Classifier
pip install -r requirements.txt
python app/app.py
```

You need the model file in `models/` — train it yourself using the notebook on Kaggle, or download from the Hugging Face Space.

---

## Food Categories (101)

<details>
<summary>Click to expand</summary>

Apple Pie, Baby Back Ribs, Baklava, Beef Carpaccio, Beef Tartare, Beet Salad, Beignets, Bibimbap, Bread Pudding, Breakfast Burrito, Bruschetta, Caesar Salad, Cannoli, Caprese Salad, Carrot Cake, Ceviche, Cheese Plate, Cheesecake, Chicken Curry, Chicken Quesadilla, Chicken Wings, Chocolate Cake, Chocolate Mousse, Churros, Clam Chowder, Club Sandwich, Crab Cakes, Creme Brulee, Croque Madame, Cup Cakes, Deviled Eggs, Donuts, Dumplings, Edamame, Eggs Benedict, Escargots, Falafel, Filet Mignon, Fish And Chips, Foie Gras, French Fries, French Onion Soup, French Toast, Fried Calamari, Fried Rice, Frozen Yogurt, Garlic Bread, Gnocchi, Greek Salad, Grilled Cheese Sandwich, Grilled Salmon, Guacamole, Gyoza, Hamburger, Hot And Sour Soup, Hot Dog, Huevos Rancheros, Hummus, Ice Cream, Lasagna, Lobster Bisque, Lobster Roll Sandwich, Macaroni And Cheese, Macarons, Miso Soup, Mussels, Nachos, Omelette, Onion Rings, Oysters, Pad Thai, Paella, Pancakes, Panna Cotta, Peking Duck, Pho, Pizza, Pork Chop, Poutine, Prime Rib, Pulled Pork Sandwich, Ramen, Ravioli, Red Velvet Cake, Risotto, Samosa, Sashimi, Scallops, Seaweed Salad, Shrimp And Grits, Spaghetti Bolognese, Spaghetti Carbonara, Spring Rolls, Steak, Strawberry Shortcake, Sushi, Tacos, Takoyaki, Tiramisu, Tuna Tartare, Waffles

</details>

---

## Dataset

[Food-101](https://www.kaggle.com/datasets/dansbecker/food-101) — 101,000 images, 101 categories, 1,000 images per class.

---

## License

MIT
