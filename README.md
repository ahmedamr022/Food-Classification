# Food Image Classifier

A deep learning web app that classifies food from images and estimates calories per serving.

> Upload a photo of food → get the name + estimated calories

**[Try the Live Demo](https://huggingface.co/spaces/BoTahex/food-image-classifier)**

---

## Demo

![App Demo](images/app_demo.png)

---

## Sample Food Classes

The model recognizes **101 different food categories** from the Food-101 dataset:

![Food Classes](images/food_classes.png)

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

## How It Works

1. ResNet50 pretrained on ImageNet is fine-tuned on the Food-101 dataset
2. Transfer learning — early layers frozen, last block + classification head retrained
3. User uploads a food image → model returns top-5 predictions with confidence + calorie estimate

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
- Optimizer: Adam (lr=1e-4 pretrained, lr=1e-3 new layers)
- Scheduler: ReduceLROnPlateau
- Augmentation: random crop, horizontal flip, rotation, color jitter
- Dropout: 0.4

---

## Project Structure

```
├── notebooks/
│   └── food-image-classifier.ipynb   # Full training pipeline (run on Kaggle)
├── app/
│   └── app.py                        # Gradio web app
├── models/
│   └── food_classifier_resnet50.pth  # Trained weights (not in repo)
├── images/                           # README images
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## How to Run Locally

```bash
git clone https://github.com/ahmedamr022/Food-Classification.git
cd Food-Classification
pip install -r requirements.txt
python app/app.py
```

You need the model file in `models/` — train it using the notebook on Kaggle, or download from the Hugging Face Space.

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
