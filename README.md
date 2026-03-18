# 👔 Fashion-MNIST Interactive Classification Dashboard

A comprehensive **Streamlit** application for training and evaluating deep learning models on the Fashion-MNIST dataset. Compare two fundamental neural network architectures: **MLP (Multi-Layer Perceptron)** and **CNN (Convolutional Neural Network)**.

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Project Workflow](#project-workflow)
- [Dataset Information](#dataset-information)
- [Model Architectures](#model-architectures)
- [Requirements](#requirements)

## ✨ Features

### 🏠 Home Page
- Project overview and description
- Dataset information
- Model architecture comparison
- Navigation guide

### 🔍 Dataset Explorer
- Load Fashion-MNIST dataset
- Display dataset statistics
- Show class distribution
- Visualize random sample images
- Detailed per-class information

### ⚙️ Model Configuration
- Select model type (MLP or CNN)
- Configure training parameters:
  - Number of epochs
  - Batch size
  - Learning rate
- View model architecture details
- Compare model strengths and weaknesses

### 🚀 Training Dashboard
- Build and compile selected model
- Train with live progress tracking
- Display model summary (layers, parameters)
- Show training curves (loss and accuracy)
- Evaluate on test set

### 📊 Evaluation Metrics
- Overall model performance metrics:
  - Accuracy, Precision, Recall, F1-Score
- Per-class performance analysis
- Confusion matrix visualization
- Training history curves

### 🔍 Error Analysis
- Error statistics and per-class error rates
- Top confusion pairs (misclassified class pairs)
- Display misclassified sample images
- Error distribution by confidence level

### 🔮 Prediction
- Upload custom images for classification
- Test with random samples from dataset
- Real-time predictions with confidence scores
- Confidence visualization for all classes

## 📁 Project Structure

```
fashion-mnist-streamlit/
│
├── app.py                           # Main Streamlit application
│
├── models/
│   ├── mlp_model.py                 # MLP model implementation
│   └── cnn_model.py                 # CNN model implementation
│
├── pipeline/
│   ├── preprocessing.py             # Data preprocessing and preparation
│   ├── training.py                  # Training pipeline and callbacks
│   ├── evaluation.py                # Model evaluation and metrics
│   └── error_analysis.py            # Error analysis and insights
│
├── utils/
│   ├── dataset_loader.py            # Fashion-MNIST dataset loading
│   └── plots.py                     # Visualization functions
│
├── saved_models/                    # Directory for trained models
│   ├── mlp_model.h5
│   └── cnn_model.h5
│
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download the Repository

```bash
cd fashion-mnist-streamlit
```

### Step 2: Create a Virtual Environment (Optional but Recommended)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install all required packages:
- **Streamlit** - Web framework
- **TensorFlow/Keras** - Deep learning
- **NumPy & Pandas** - Data processing
- **Scikit-learn** - Machine learning utilities
- **Matplotlib & Seaborn** - Plotting
- **PIL & OpenCV** - Image processing

## 📖 Usage

### Running the Application

```bash
streamlit run app.py
```

The application will start at `http://localhost:8501` and open in your default browser.

### Workflow Steps

1. **Start at Home Page** - Understand the project and dataset
2. **Load Dataset** - Go to Dataset Explorer and click "Load Dataset"
3. **Configure Model** - Go to Model Configuration and set parameters
4. **Train Model** - Go to Training Dashboard and click "Start Training"
5. **Evaluate** - View detailed metrics in Evaluation Metrics page
6. **Analyze Errors** - Examine model mistakes in Error Analysis page
7. **Make Predictions** - Test the model on new images in Prediction page

## 🔄 Project Workflow

```
Dataset Loading
      ↓
Dataset Exploration & Analysis
      ↓
Model Configuration
      ↓
Model Training
      ↓
Performance Evaluation
      ↓
Error Analysis
      ↓
Single Image Prediction
```

## 📊 Dataset Information

**Fashion-MNIST** is a dataset of Zalando's article images consisting of:

| Aspect | Detail |
|--------|--------|
| **Total Images** | 70,000 |
| **Training Set** | 60,000 images |
| **Test Set** | 10,000 images |
| **Image Size** | 28×28 pixels |
| **Channels** | 1 (Grayscale) |
| **Classes** | 10 clothing types |
| **Format** | Integer values 0-255 |

### Classes (0-9)

| ID | Class | ID | Class |
|----|-------|----|----- - |
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

## 🧠 Model Architectures

### MLP (Multi-Layer Perceptron)

**Architecture:**
```
Input (784) 
    ↓
Dense(128, ReLU)
    ↓
Dropout(0.2)
    ↓
Dense(64, ReLU)
    ↓
Dropout(0.2)
    ↓
Output(10, Softmax)
```

**Characteristics:**
- ✅ Fast training
- ✅ Low memory usage
- ✅ Simple and interpretable
- ❌ Ignores spatial structure
- ❌ Less effective for images

**Parameters:** ~101,770

---

### CNN (Convolutional Neural Network)

**Architecture:**
```
Input (28×28×1)
    ↓
Conv2D(32, 3×3, ReLU)
    ↓
MaxPooling(2×2)
    ↓
Conv2D(64, 3×3, ReLU)
    ↓
MaxPooling(2×2)
    ↓
Flatten
    ↓
Dense(64, ReLU)
    ↓
Dropout(0.2)
    ↓
Output(10, Softmax)
```

**Characteristics:**
- ✅ Exploits spatial structure
- ✅ Translation invariant
- ✅ Industry standard for images
- ❌ Slower training
- ❌ More complex to understand

**Parameters:** ~51,914

## 📋 Requirements

### Core Libraries
- **streamlit** - Web framework for ML apps
- **tensorflow** - Deep learning framework
- **keras** - High-level neural networks API
- **numpy** - Numerical computing
- **pandas** - Data manipulation
- **scikit-learn** - Machine learning utilities
- **matplotlib** - Plotting library
- **seaborn** - Statistical visualization
- **pillow** - Image processing
- **opencv-python** - Computer vision
- **plotly** - Interactive visualizations

See [requirements.txt](requirements.txt) for exact versions.

## 🎓 Educational Value

This project is designed as an educational tool that demonstrates:

1. **Complete ML Pipeline**
   - Data loading and exploration
   - Preprocessing and normalization
   - Model building and training
   - Evaluation and analysis

2. **Architecture Comparison**
   - Understanding different neural network types
   - Impact of architecture on performance
   - Trade-offs between models

3. **Model Evaluation**
   - Multiple evaluation metrics
   - Confusion matrices
   - Per-class analysis

4. **Error Analysis**
   - Understanding model failures
   - Identifying weak areas
   - Learning from mistakes

5. **Interactive Development**
   - Real-time parameter tuning
   - Instant feedback
   - Visual feedback and insights

## 💡 Tips for Best Results

1. **Data Understanding** - Explore the dataset first
2. **Start Simple** - Begin with fewer epochs to understand the process
3. **Monitor Metrics** - Watch accuracy and loss curves to detect overfitting
4. **Analyze Errors** - Learn which classes are difficult for the model
5. **Experiment** - Try different configurations to improve performance

## 🔧 Troubleshooting

### Issue: CUDA/GPU not found
- Solution: The app will automatically use CPU if GPU isn't available

### Issue: Out of Memory
- Solution: Reduce batch size in Model Configuration

### Issue: Slow Training
- Solution: Use MLP instead of CNN for faster training on CPU

### Issue: Import Errors
- Solution: Run `pip install -r requirements.txt` again

## 📝 Code Quality

The codebase follows best practices:
- ✅ Modular architecture
- ✅ Clear code comments
- ✅ Type hints
- ✅ Error handling
- ✅ Professional documentation
- ✅ Reusable components

## 🎯 Future Enhancements

- [ ] Model persistence and loading
- [ ] Batch prediction
- [ ] Data augmentation strategies
- [ ] Ensemble methods
- [ ] Transfer learning options
- [ ] Model comparison metrics
- [ ] Export predictions to CSV
- [ ] Custom dataset support

## 📄 License

This project is created for educational purposes.

## 👨‍💻 Author

Created as a comprehensive AI/ML project for university coursework.

---

**Happy Learning! 🎓**

For questions or issues, refer to the inline code documentation or Streamlit docs at https://docs.streamlit.io/.
