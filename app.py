"""
Fashion-MNIST Interactive Classification Dashboard
A comprehensive Streamlit application for training and evaluating deep learning models
"""

import streamlit as st
import numpy as np
import pandas as pd
import os
from io import BytesIO
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px

# Import custom modules
from utils.dataset_loader import FashionMNISTLoader
from utils.plots import PlotGenerator
from pipeline.preprocessing import DataPreprocessor
from pipeline.training import TrainingPipeline
from pipeline.evaluation import ModelEvaluator
from pipeline.error_analysis import ErrorAnalyzer
from models.mlp_model import MLPModel
from models.cnn_model import CNNModel


# Configuration
st.set_page_config(
    page_title="Fashion-MNIST Classification",
    page_icon="👔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .section-header {
        border-bottom: 3px solid #1f77b4;
        padding-bottom: 1rem;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
def init_session_state():
    """Initialize Streamlit session state variables"""
    if 'X_train' not in st.session_state:
        st.session_state.X_train = None
    if 'y_train' not in st.session_state:
        st.session_state.y_train = None
    if 'X_test' not in st.session_state:
        st.session_state.X_test = None
    if 'y_test' not in st.session_state:
        st.session_state.y_test = None
    if 'dataset_loaded' not in st.session_state:
        st.session_state.dataset_loaded = False
    if 'models' not in st.session_state:
        st.session_state.models = {}
    if 'training_history' not in st.session_state:
        st.session_state.training_history = {}
    if 'predictions' not in st.session_state:
        st.session_state.predictions = {}


# Page functions
def page_home():
    """Home page with project description"""
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.title("👔 Fashion-MNIST Classification Dashboard")
        st.markdown("---")
        
        st.markdown("""
        ## Welcome to the ML Classification Dashboard!
        
        This interactive application demonstrates the complete machine learning workflow using the **Fashion-MNIST** dataset.
        
        ### 📊 Project Overview
        The Fashion-MNIST dataset contains 70,000 grayscale images of clothing items (28×28 pixels each).
        It's a challenging dataset that serves as a modern replacement for the traditional MNIST handwritten digits dataset.
        
        ### 🎯 Objective
        Compare two fundamental deep learning architectures for image classification:
        - **MLP (Multi-Layer Perceptron)** - Fully connected neural network
        - **CNN (Convolutional Neural Network)** - Specialized for image processing
        """)
    
    with col2:
        st.markdown("")
        st.markdown("")
        st.info("""
        ### 📈 Dataset Stats
        - **Total Images**: 70,000
        - **Train/Test Split**: 60,000 / 10,000
        - **Image Size**: 28×28 pixels
        - **Classes**: 10 clothing types
        - **Format**: Grayscale (1 channel)
        """)
    
    # Dataset information
    st.markdown("---")
    st.subheader("👕 Fashion-MNIST Classes")
    
    classes_info = {
        "Class": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
        "Item": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
    }
    
    col1, col2 = st.columns(2)
    with col1:
        st.table(pd.DataFrame(classes_info).iloc[:5])
    with col2:
        st.table(pd.DataFrame(classes_info).iloc[5:])
    
    # Model comparison
    st.markdown("---")
    st.subheader("🧠 Model Architecture Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Multi-Layer Perceptron (MLP)")
        st.markdown("""
        **Architecture:**
        - Flatten layer (28×28 → 784)
        - Dense(128, ReLU)
        - Dropout(0.2)
        - Dense(64, ReLU)
        - Dropout(0.2)
        - Output(10, Softmax)
        
        **Pros:**
        ✅ Fast training  
        ✅ Low memory usage  
        ✅ Simple to understand  
        
        **Cons:**
        ❌ Ignores spatial structure  
        ❌ Less effective for images  
        ❌ More parameters
        """)
    
    with col2:
        st.markdown("### Convolutional Neural Network (CNN)")
        st.markdown("""
        **Architecture:**
        - Conv2D(32, 3×3) + MaxPool(2×2)
        - Conv2D(64, 3×3) + MaxPool(2×2)
        - Flatten
        - Dense(64, ReLU)
        - Dropout(0.2)
        - Output(10, Softmax)
        
        **Pros:**
        ✅ Exploits spatial features  
        ✅ Translation invariance  
        ✅ Industry standard  
        
        **Cons:**
        ❌ Slower training  
        ❌ More complex  
        ❌ Needs more data
        """)
    
    # Navigation guide
    st.markdown("---")
    st.subheader("🗺️ How to Use This Dashboard")
    
    steps = """
    1. **Dataset Explorer** → Load and explore the Fashion-MNIST dataset
    2. **Model Configuration** → Set up training parameters for your model
    3. **Training Dashboard** → Train the selected model with live progress
    4. **Evaluation Metrics** → View comprehensive performance metrics
    5. **Error Analysis** → Analyze model errors and misclassifications
    6. **Prediction** → Test the model with custom images or samples
    """
    st.markdown(steps)


def page_dataset_explorer():
    """Dataset Explorer page"""
    st.title("🔍 Dataset Explorer")
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Load Fashion-MNIST Dataset")
    with col2:
        if st.button("📥 Load Dataset", key="load_dataset"):
            with st.spinner("Loading Fashion-MNIST dataset..."):
                X_train, y_train, X_test, y_test = FashionMNISTLoader.load_data()
                X_train, X_test = FashionMNISTLoader.normalize_data(X_train, X_test)
                
                st.session_state.X_train = X_train
                st.session_state.y_train = y_train
                st.session_state.X_test = X_test
                st.session_state.y_test = y_test
                st.session_state.dataset_loaded = True
                st.success("✅ Dataset loaded successfully!")
    
    if st.session_state.dataset_loaded:
        # Dataset Statistics
        st.subheader("📊 Dataset Statistics")
        stats = FashionMNISTLoader.get_dataset_statistics(
            st.session_state.X_train, st.session_state.y_train,
            st.session_state.X_test, st.session_state.y_test
        )
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Training Samples", f"{stats['train_samples']:,}")
        with col2:
            st.metric("Test Samples", f"{stats['test_samples']:,}")
        with col3:
            st.metric("Image Shape", f"{stats['image_shape']}")
        with col4:
            st.metric("Number of Classes", stats['num_classes'])
        
        # Class Distribution
        st.subheader("📈 Class Distribution")
        PlotGenerator.plot_class_distribution(
            st.session_state.y_train,
            FashionMNISTLoader.CLASS_NAMES
        )
        
        # Sample Images
        st.subheader("🖼️ Sample Images from Dataset")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Training Data Samples**")
            if st.button("🎲 Show Random Samples", key="random_train"):
                random_idx = np.random.choice(len(st.session_state.X_train), 10)
                PlotGenerator.plot_sample_images(
                    st.session_state.X_train[random_idx],
                    st.session_state.y_train[random_idx],
                    FashionMNISTLoader.CLASS_NAMES
                )
        
        with col2:
            st.markdown("**Test Data Samples**")
            if st.button("🎲 Show Random Samples", key="random_test"):
                random_idx = np.random.choice(len(st.session_state.X_test), 10)
                PlotGenerator.plot_sample_images(
                    st.session_state.X_test[random_idx],
                    st.session_state.y_test[random_idx],
                    FashionMNISTLoader.CLASS_NAMES
                )
        
        # Detailed Class Information
        st.subheader("📋 Detailed Class Information")
        class_info = []
        for class_id, count in stats['class_distribution'].items():
            class_info.append({
                "Class ID": class_id.split()[0],
                "Class Name": class_id,
                "Samples": count,
                "Percentage": f"{count/stats['train_samples']*100:.1f}%"
            })
        
        st.dataframe(
            pd.DataFrame(class_info),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning("⚠️ Please load the dataset first!")


def page_model_configuration():
    """Model Configuration page"""
    st.title("⚙️ Model Configuration")
    st.markdown("---")
    
    if not st.session_state.dataset_loaded:
        st.warning("⚠️ Please load the dataset first in the Dataset Explorer page!")
        return
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Model Settings")
        
        model_type = st.selectbox(
            "Select Model Type",
            ["MLP", "CNN"],
            key="model_type"
        )
        
        epochs = st.slider("Number of Epochs", 5, 50, 20, key="epochs")
        batch_size = st.selectbox("Batch Size", [16, 32, 64, 128], index=1, key="batch_size")
        learning_rate = st.slider("Learning Rate", 0.0001, 0.01, 0.001, 0.0001, key="lr")
        
        st.markdown("---")
        st.subheader("Configuration Summary")
        st.info(f"""
        **Selected Configuration:**
        - Model: {model_type}
        - Epochs: {epochs}
        - Batch Size: {batch_size}
        - Learning Rate: {learning_rate}
        """)
    
    with col2:
        st.subheader("Model Architecture")
        
        if model_type == "MLP":
            model_info = MLPModel.get_model_info()
        else:
            model_info = CNNModel.get_model_info()
        
        st.markdown(f"### {model_info['name']}")
        
        st.markdown("**Architecture:**")
        for i, layer in enumerate(model_info['architecture'], 1):
            st.markdown(f"  {i}. {layer}")
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            st.markdown("**Strengths:**")
            for strength in model_info['strengths']:
                st.markdown(f"  • {strength}")
        
        with col_b:
            st.markdown("**Weaknesses:**")
            for weakness in model_info['weaknesses']:
                st.markdown(f"  • {weakness}")
        
        st.markdown("**Use Cases:**")
        for use_case in model_info['use_cases']:
            st.markdown(f"  • {use_case}")


def page_training_dashboard():
    """Training Dashboard page"""
    st.title("🚀 Training Dashboard")
    st.markdown("---")
    
    if not st.session_state.dataset_loaded:
        st.warning("⚠️ Please load the dataset first!")
        return
    
    # Configuration section
    with st.container():
        st.subheader("⚙️ Training Configuration")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            # Direct model selection (ensures correct model is used)
            model_type = st.selectbox(
                "Select Model",
                ["MLP", "CNN"],
                key="training_model_type"
            )
        
        with col2:
            epochs = st.number_input("Epochs", 5, 50, 20, key="training_epochs")
        
        with col3:
            batch_size = st.selectbox("Batch Size", [16, 32, 64, 128], index=1, key="training_batch_size")
        
        with col4:
            learning_rate = st.number_input("Learning Rate", 0.0001, 0.01, 0.001, 0.0001, key="training_lr", format="%.6f")
    
    # Display selected configuration
    st.info(f"""
    **📋 Training Configuration:**
    - Model: **{model_type}** {"🧠 MLP - Fast, Baseline" if model_type == "MLP" else "🧠 CNN - Accurate, Spatial-aware"}
    - Epochs: **{epochs}**
    - Batch Size: **{batch_size}**
    - Learning Rate: **{learning_rate}**
    """)
    
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader(f"🎯 Training {model_type} Model")
    
    with col2:
        train_button = st.button("▶️ Start Training", key="start_training", use_container_width=True)
    
    if train_button:
        # Validate configuration
        if model_type not in ["MLP", "CNN"]:
            st.error("❌ Invalid model type selected!")
            return
        
        st.info(f"🔄 Starting {model_type} training with configuration: Epochs={epochs}, Batch Size={batch_size}, LR={learning_rate}")
        
        try:
            with st.spinner(f"📊 Preparing data for {model_type}..."):
                # Prepare data based on model type
                if model_type == "MLP":
                    X_train, X_val, y_train, y_val, X_test, y_test = DataPreprocessor.prepare_data_for_mlp(
                        st.session_state.X_train, st.session_state.y_train,
                        st.session_state.X_test, st.session_state.y_test
                    )
                    st.success("✅ Data prepared for MLP (flattened input shape: 784)")
                else:
                    X_train, X_val, y_train, y_val, X_test, y_test = DataPreprocessor.prepare_data_for_cnn(
                        st.session_state.X_train, st.session_state.y_train,
                        st.session_state.X_test, st.session_state.y_test
                    )
                    st.success("✅ Data prepared for CNN (4D input shape: (batch, 28, 28, 1))")
            
            with st.spinner(f"🏗️  Building {model_type} model..."):
                # Build and compile model
                if model_type == "MLP":
                    model = MLPModel.create(learning_rate=learning_rate)
                    st.success("✅ MLP model built successfully")
                else:
                    model = CNNModel.create(learning_rate=learning_rate)
                    st.success("✅ CNN model built successfully")
            
            # Display model summary
            st.subheader("📋 Model Summary")
            model_summary = TrainingPipeline.get_model_summary(model)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Parameters", f"{model_summary['total_parameters']:,}")
            with col2:
                st.metric("Trainable Parameters", f"{model_summary['trainable_parameters']:,}")
            with col3:
                st.metric("Non-trainable Parameters", f"{model_summary['non_trainable_parameters']:,}")
            with col4:
                st.metric("Number of Layers", model_summary['layers'])
            
            # Training progress section
            st.markdown("---")
            st.subheader("🏃 Training Progress")
            
            with st.spinner(f"⏳ Training {model_type} model for {epochs} epochs..."):
                history = TrainingPipeline.train_model(
                    model,
                    X_train, y_train,
                    X_val, y_val,
                    epochs=epochs,
                    batch_size=batch_size,
                    model_name=f"{model_type.lower()}_model"
                )
            
            st.success(f"✅ {model_type} training completed successfully!")
            
            # Store model and history in session state
            st.session_state.models[model_type] = model
            st.session_state.training_history[model_type] = history
            
            # Display training curves
            st.markdown("---")
            st.subheader("📊 Training History Visualization")
            st.markdown(f"**Training Metrics for {model_type} Model:**")
            PlotGenerator.plot_training_history(history)
            
            # Evaluate on test set
            with st.spinner(f"🔍 Evaluating {model_type} on test set..."):
                test_loss, test_accuracy = TrainingPipeline.evaluate_model(model, X_test, y_test)
            
            # Test set performance metrics
            st.markdown("---")
            st.subheader("🎯 Test Set Performance")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Test Loss", f"{test_loss:.4f}")
            with col2:
                st.metric("Test Accuracy", f"{test_accuracy:.2%}")
            with col3:
                st.metric("Error Rate", f"{(1-test_accuracy):.2%}")
            
            # Summary box
            st.success(f"""
            ### 🏆 {model_type} Training Summary
            - **Final Test Accuracy:** {test_accuracy:.2%}
            - **Test Loss:** {test_loss:.4f}
            - **Model Saved:** saved_models/{model_type.lower()}_model.h5
            - **Total Parameters:** {model_summary['total_parameters']:,}
            
            The {model_type} model is now available in the dropdown menus for evaluation and prediction!
            """)
            
        except Exception as e:
            st.error(f"❌ Training failed with error: {str(e)}")
            st.exception(e)


def page_evaluation_metrics():
    """Evaluation Metrics page"""
    st.title("📊 Evaluation Metrics")
    st.markdown("---")
    
    if not st.session_state.models:
        st.warning("⚠️ Please train a model first in the Training Dashboard!")
        return
    
    # Model selection
    model_choice = st.selectbox("Select Model", list(st.session_state.models.keys()))
    
    if model_choice:
        model = st.session_state.models[model_choice]
        
        # Prepare data for evaluation
        if model_choice == "MLP":
            _, _, _, _, X_test, y_test = DataPreprocessor.prepare_data_for_mlp(
                st.session_state.X_train, st.session_state.y_train,
                st.session_state.X_test, st.session_state.y_test
            )
        else:
            _, _, _, _, X_test, y_test = DataPreprocessor.prepare_data_for_cnn(
                st.session_state.X_train, st.session_state.y_train,
                st.session_state.X_test, st.session_state.y_test
            )
        
        # Get predictions
        y_pred_probs = ModelEvaluator.get_prediction_probabilities(model, X_test)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_test_labels = np.argmax(y_test, axis=1)
        
        # Calculate metrics
        with st.spinner("Calculating metrics..."):
            metrics = ModelEvaluator.calculate_metrics(y_test_labels, y_pred)
            per_class_metrics = ModelEvaluator.calculate_per_class_metrics(
                y_test_labels, y_pred, FashionMNISTLoader.CLASS_NAMES
            )
        
        # Display overall metrics
        st.subheader(f"Overall Metrics - {model_choice} Model")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        with col2:
            st.metric("Precision", f"{metrics['precision']:.4f}")
        with col3:
            st.metric("Recall", f"{metrics['recall']:.4f}")
        with col4:
            st.metric("F1-Score", f"{metrics['f1_score']:.4f}")
        
        # Training curves
        st.subheader("📈 Training Curves")
        if model_choice in st.session_state.training_history:
            PlotGenerator.plot_training_history(st.session_state.training_history[model_choice])
        
        # Per-class metrics
        st.subheader("📋 Per-Class Performance")
        per_class_df = []
        for class_name, metrics_dict in per_class_metrics.items():
            per_class_df.append({
                "Class": class_name,
                "Precision": f"{metrics_dict['precision']:.4f}",
                "Recall": f"{metrics_dict['recall']:.4f}",
                "F1-Score": f"{metrics_dict['f1_score']:.4f}",
                "Samples": metrics_dict['support']
            })
        
        st.dataframe(pd.DataFrame(per_class_df), use_container_width=True, hide_index=True)
        
        # Confusion Matrix
        st.subheader("🔢 Confusion Matrix")
        PlotGenerator.plot_confusion_matrix(y_test_labels, y_pred, FashionMNISTLoader.CLASS_NAMES)


def page_error_analysis():
    """Error Analysis page"""
    st.title("🔍 Error Analysis")
    st.markdown("---")
    
    if not st.session_state.models:
        st.warning("⚠️ Please train a model first!")
        return
    
    model_choice = st.selectbox("Select Model", list(st.session_state.models.keys()), key="error_model")
    
    if model_choice:
        model = st.session_state.models[model_choice]
        
        # Prepare data
        if model_choice == "MLP":
            _, _, _, _, X_test, y_test = DataPreprocessor.prepare_data_for_mlp(
                st.session_state.X_train, st.session_state.y_train,
                st.session_state.X_test, st.session_state.y_test
            )
        else:
            _, _, _, _, X_test, y_test = DataPreprocessor.prepare_data_for_cnn(
                st.session_state.X_train, st.session_state.y_train,
                st.session_state.X_test, st.session_state.y_test
            )
        
        # Get predictions
        y_pred_probs = ModelEvaluator.get_prediction_probabilities(model, X_test)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_test_labels = np.argmax(y_test, axis=1)
        
        # Error statistics
        st.subheader("📊 Error Statistics")
        error_stats = ErrorAnalyzer.get_error_statistics(y_test_labels, y_pred, FashionMNISTLoader.CLASS_NAMES)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Samples", error_stats['total_samples'])
        with col2:
            st.metric("Total Errors", error_stats['total_errors'])
        with col3:
            st.metric("Error Rate", f"{error_stats['overall_error_rate']:.2%}")
        
        # Per-class error rates
        st.subheader("📈 Per-Class Error Analysis")
        error_df = []
        for class_name, error_info in error_stats['per_class_errors'].items():
            error_df.append({
                "Class": class_name,
                "Errors": error_info['error_count'],
                "Total": error_info['total_samples'],
                "Error Rate": f"{error_info['error_rate']:.2%}"
            })
        st.dataframe(pd.DataFrame(error_df), use_container_width=True, hide_index=True)
        
        # Top confusion pairs
        st.subheader("🔀 Top Confusion Pairs")
        confusion_pairs = ErrorAnalyzer.get_confusion_pairs(y_test_labels, y_pred, FashionMNISTLoader.CLASS_NAMES, top_k=10)
        
        if confusion_pairs:
            confusion_df = pd.DataFrame(confusion_pairs)
            st.dataframe(confusion_df, use_container_width=True, hide_index=True)
        else:
            st.success("No confusion pairs found! Model is perfect!")
        
        # Misclassified images
        st.subheader("❌ Misclassified Samples")
        st.markdown("Sample of images that were incorrectly classified:")
        
        # Reshape X_test for visualization if it's from CNN
        X_test_viz = st.session_state.X_test
        if X_test_viz.ndim == 4:  # CNN format
            X_test_viz = X_test_viz.reshape(X_test_viz.shape[0], X_test_viz.shape[1], X_test_viz.shape[2])
        
        PlotGenerator.plot_misclassified_samples(X_test_viz, y_test_labels, y_pred, FashionMNISTLoader.CLASS_NAMES, num_samples=10)


def page_prediction():
    """Prediction page"""
    st.title("🔮 Prediction")
    st.markdown("---")
    
    if not st.session_state.models:
        st.warning("⚠️ Please train a model first!")
        return
    
    model_choice = st.selectbox("Select Model for Prediction", list(st.session_state.models.keys()), key="pred_model")
    
    if model_choice:
        model = st.session_state.models[model_choice]
        
        st.subheader("📸 Image Upload")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Option 1: Upload Custom Image**")
            uploaded_file = st.file_uploader("Choose an image file", type=["jpg", "jpeg", "png", "bmp"])
            
            if uploaded_file:
                image = Image.open(uploaded_file).convert('L')  # Convert to grayscale
                image = image.resize((28, 28))
                image_array = np.array(image)
                
                st.image(image, caption="Uploaded Image", width=200)
                
                # Prepare and predict
                prepared_image = DataPreprocessor.prepare_image_for_prediction(image_array, model_choice)
                probabilities = model.predict(prepared_image, verbose=0)[0]
                predicted_class = np.argmax(probabilities)
                confidence = probabilities[predicted_class]
                
                st.success(f"Predicted Class: **{FashionMNISTLoader.CLASS_NAMES[predicted_class]}**")
                st.info(f"Confidence: **{confidence:.2%}**")
                
                # Show prediction confidence
                PlotGenerator.plot_prediction_confidence(probabilities, FashionMNISTLoader.CLASS_NAMES)
        
        with col2:
            st.markdown("**Option 2: Test Dataset Sample**")
            
            if st.button("🎲 Random Test Sample", key="random_test_pred"):
                random_idx = np.random.randint(0, len(st.session_state.X_test))
                test_image = st.session_state.X_test[random_idx]
                true_label = st.session_state.y_test[random_idx]
                
                st.image(test_image, caption=f"True Label: {FashionMNISTLoader.CLASS_NAMES[true_label]}", width=200)
                
                # Prepare and predict
                prepared_image = DataPreprocessor.prepare_image_for_prediction(test_image, model_choice)
                probabilities = model.predict(prepared_image, verbose=0)[0]
                predicted_class = np.argmax(probabilities)
                confidence = probabilities[predicted_class]
                
                if predicted_class == true_label:
                    st.success(f"✅ Correct Prediction: **{FashionMNISTLoader.CLASS_NAMES[predicted_class]}**")
                else:
                    st.error(f"❌ Wrong Prediction: **{FashionMNISTLoader.CLASS_NAMES[predicted_class]}** (Expected: {FashionMNISTLoader.CLASS_NAMES[true_label]})")
                
                st.info(f"Confidence: **{confidence:.2%}**")
                
                # Show prediction confidence
                PlotGenerator.plot_prediction_confidence(probabilities, FashionMNISTLoader.CLASS_NAMES)


def page_model_comparison():
    """Model Comparison page - Compare CNN and MLP performance"""
    st.title("⚖️ Model Comparison (CNN vs MLP)")
    st.markdown("---")
    
    if not st.session_state.models:
        st.warning("⚠️ Please train at least one model first!")
        return
    
    st.subheader("📊 Model Performance Comparison")
    
    # Initialize comparison cache in session state
    if 'comparison_cache' not in st.session_state:
        st.session_state.comparison_cache = {}
        st.session_state.comparison_models = set()
    
    # Get list of trained models
    trained_models = list(st.session_state.models.keys())
    current_models_set = set(trained_models)
    
    # Check if we need to recalculate (models changed)
    if current_models_set != st.session_state.comparison_models:
        st.session_state.comparison_cache = {}
        st.session_state.comparison_models = current_models_set
    
    # Calculate comparison data with caching
    comparison_data = _get_cached_comparison_data(trained_models)
    
    # Display comparison metrics
    with st.expander("📈 Detailed Metrics Comparison", expanded=True):
        comparison_df = []
        for model_name, metrics in comparison_data.items():
            comparison_df.append({
                "Model": model_name,
                "Accuracy": f"{metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)",
                "Precision": f"{metrics['precision']:.4f}",
                "Recall": f"{metrics['recall']:.4f}",
                "F1-Score": f"{metrics['f1_score']:.4f}"
            })
        
        st.dataframe(pd.DataFrame(comparison_df), use_container_width=True, hide_index=True)
    
    # Create comparison visualizations in tabs
    tab1, tab2, tab3 = st.tabs(["📊 Accuracy Comparison", "⚡ Model Complexity", "📋 Architecture Summary"])
    
    with tab1:
        _display_accuracy_comparison(comparison_data)
    
    with tab2:
        _display_model_complexity()
    
    with tab3:
        _display_architecture_summary()
    
    # Winner announcement
    st.markdown("---")
    st.subheader("🏆 Performance Summary")
    _display_performance_summary(comparison_data)


def _get_cached_comparison_data(trained_models):
    """Calculate comparison metrics with caching to avoid redundant inference"""
    comparison_data = {}
    
    for model_name in trained_models:
        # Use cached result if available
        if model_name in st.session_state.comparison_cache:
            comparison_data[model_name] = st.session_state.comparison_cache[model_name]
            continue
        
        model = st.session_state.models[model_name]
        
        # Prepare data based on model type
        if model_name == "MLP":
            _, _, _, _, X_test, y_test = DataPreprocessor.prepare_data_for_mlp(
                st.session_state.X_train, st.session_state.y_train,
                st.session_state.X_test, st.session_state.y_test
            )
        else:  # CNN
            _, _, _, _, X_test, y_test = DataPreprocessor.prepare_data_for_cnn(
                st.session_state.X_train, st.session_state.y_train,
                st.session_state.X_test, st.session_state.y_test
            )
        
        # Get predictions
        y_pred_probs = ModelEvaluator.get_prediction_probabilities(model, X_test)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_test_labels = np.argmax(y_test, axis=1)
        
        # Calculate metrics
        metrics = ModelEvaluator.calculate_metrics(y_test_labels, y_pred)
        
        # Cache the result
        st.session_state.comparison_cache[model_name] = metrics
        comparison_data[model_name] = metrics
    
    return comparison_data


def _display_accuracy_comparison(comparison_data):
    """Display accuracy comparison visualization"""
    st.subheader("Accuracy Comparison")
    
    # Prepare data for visualization
    models_list = list(comparison_data.keys())
    accuracy_values = [comparison_data[m]['accuracy'] * 100 for m in models_list]
    
    fig = go.Figure()
    colors = ['#FF6B6B' if m == 'CNN' else '#4ECDC4' for m in models_list]
    
    fig.add_trace(go.Bar(
        x=models_list,
        y=accuracy_values,
        marker=dict(color=colors),
        text=[f"{acc:.2f}%" for acc in accuracy_values],
        textposition='auto',
    ))
    
    fig.update_layout(
        title="Final Test Accuracy Comparison",
        xaxis_title="Model",
        yaxis_title="Accuracy (%)",
        yaxis_range=[0, 100],
        showlegend=False,
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Metrics comparison
    st.markdown("### Detailed Accuracy Metrics")
    metric_cols = st.columns(len(models_list))
    
    for idx, model_name in enumerate(models_list):
        with metric_cols[idx]:
            acc = comparison_data[model_name]['accuracy']
            st.metric(f"{model_name} Accuracy", f"{acc*100:.2f}%")


def _display_model_complexity():
    """Display model complexity and parameter comparison"""
    st.subheader("Model Complexity Comparison")
    
    # Model summary
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🧠 MLP Model")
        st.markdown("""
        **Parameters:** ~101,770
        **Complexity:** Low
        **Training Speed:** Fast (1-2 min)
        **Advantages:**
        - Quick training
        - Simple to understand
        - Good baseline
        
        **Architecture:**
        - Flatten → Dense(128) → Dense(64) → Output(10)
        """)
    
    with col2:
        st.markdown("### 🧠 CNN Model")
        st.markdown("""
        **Parameters:** ~51,914
        **Complexity:** High
        **Training Speed:** Moderate (3-5 min)
        **Advantages:**
        - Better accuracy
        - Spatial awareness
        - Fewer parameters
        
        **Architecture:**
        - Conv2D(32) → Pool → Conv2D(64) → Pool → Dense(64) → Output(10)
        """)
    
    # Comparison chart
    fig2 = go.Figure()
    
    fig2.add_trace(go.Bar(
        name='Parameters',
        x=['MLP', 'CNN'],
        y=[101770, 51914],
        marker_color=['#4ECDC4', '#FF6B6B'],
        text=['101,770', '51,914'],
        textposition='auto',
    ))
    
    fig2.update_layout(
        title="Model Parameters Comparison",
        yaxis_title="Number of Parameters",
        showlegend=False,
        height=400
    )
    st.plotly_chart(fig2, use_container_width=True)


def _display_architecture_summary():
    """Display detailed architecture comparison table"""
    st.subheader("Model Architecture Comparison")
    
    comparison_table = {
        "Aspect": [
            "Type",
            "Total Parameters",
            "Input Format",
            "Key Feature",
            "Training Time",
            "Expected Accuracy",
            "Best Use Case",
            "Strengths",
            "Weaknesses"
        ],
        "MLP": [
            "Fully Connected",
            "~101,770",
            "Flattened (784)",
            "Dense layers only",
            "1-2 minutes",
            "88-90%",
            "Baseline comparison",
            "Fast, Simple",
            "Ignores spatial structure"
        ],
        "CNN": [
            "Convolutional",
            "~51,914",
            "2D Images (28×28×1)",
            "Convolution + Pooling",
            "3-5 minutes",
            "92-94%",
            "Production models",
            "Better accuracy, Spatial awareness",
            "Slower, More complex"
        ]
    }
    
    st.dataframe(pd.DataFrame(comparison_table), use_container_width=True, hide_index=True)


def _display_performance_summary(comparison_data):
    """Display performance summary and winner announcement"""
    if len(comparison_data) == 2:
        accuracies = {k: v['accuracy'] for k, v in comparison_data.items()}
        winner = max(accuracies, key=accuracies.get)
        difference = abs(accuracies['CNN'] - accuracies['MLP']) * 100
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Best Model", winner)
        with col2:
            st.metric("Accuracy Difference", f"{difference:.2f}%")
        with col3:
            loser_name = 'MLP' if winner == 'CNN' else 'CNN'
            advantage = (accuracies[winner] / accuracies[loser_name] - 1) * 100
            st.metric("Winner Advantage", f"{advantage:.1f}% better")
        
        conclusion_text = (
            f"CNN outperforms MLP by {difference:.2f}% suggesting spatial features are important for this dataset."
            if winner == 'CNN'
            else f"MLP is competitive with CNN while being {difference:.2f}% faster to train."
        )
        
        st.success(f"""
        ### 🎯 Conclusion
        **{winner}** model performs better on this task with **{accuracies[winner]*100:.2f}%** accuracy!
        
        {conclusion_text}
        """)
    else:
        st.info("Train both MLP and CNN models to see a full comparison!")


# Main application
def main():
    """Main application function"""
    init_session_state()
    
    # Sidebar navigation
    st.sidebar.title("🎯 Navigation")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Select Page",
        ["🏠 Home", "🔍 Dataset Explorer", "⚙️ Model Configuration",
         "🚀 Training Dashboard", "📊 Evaluation Metrics", "⚖️ Model Comparison",
         "🔍 Error Analysis", "🔮 Prediction"],
        key="page_selection"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    ### About This Project
    
    **Fashion-MNIST Classification Dashboard**
    
    A comprehensive Streamlit application for training and evaluating deep learning models on the Fashion-MNIST dataset.
    
    Compare MLP and CNN architectures with full training, evaluation, and analysis capabilities.
    """)
    
    # Route to pages
    if "Home" in page:
        page_home()
    elif "Dataset" in page:
        page_dataset_explorer()
    elif "Configuration" in page:
        page_model_configuration()
    elif "Training" in page:
        page_training_dashboard()
    elif "Evaluation" in page:
        page_evaluation_metrics()
    elif "Comparison" in page:
        page_model_comparison()
    elif "Error" in page:
        page_error_analysis()
    elif "Prediction" in page:
        page_prediction()


if __name__ == "__main__":
    main()
