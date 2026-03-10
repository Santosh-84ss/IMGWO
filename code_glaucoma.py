# Import necessary libraries
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from scipy.fftpack import dct
import pywt
from skimage.filters import gabor
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from scipy import ndimage
import pandas as pd
import random
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# For reproducibility
np.random.seed(42)
random.seed(42)

# Define constants
IMG_SIZE = 256  # Resize images to this size
FDCT_ALPHA = 0.7  # Parameter for FDCT
PCA_COMPONENTS = 50  # Number of PCA components
N_COMPONENTS_LDA = 1  # Number of LDA components (for binary classification)
ELM_HIDDEN_UNITS = 100  # Number of hidden units in ELM
IMGWO_ITERATIONS = 50  # Number of iterations for IMGWO
IMGWO_WOLVES = 10  # Number of wolves in IMGWO
PATCH_SIZE = 16  # Patch size for explanation

# ====================== PREPROCESSING ======================

def extract_roi(image)
    
    Extract the Region of Interest (ROI) from a fundus image.
    This implementation uses circular cropping to focus on the optic disc and surrounding areas.
    
    # Convert to grayscale if needed
    if len(image.shape) == 3
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else
        gray = image.copy()
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Enhance contrast using CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)
    
    # Detect circles using Hough Circle Transform
    circles = cv2.HoughCircles(enhanced, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
                              param1=50, param2=30, minRadius=30, maxRadius=150)
    
    # If circles are detected, use the first one to extract ROI
    if circles is not None
        circles = np.uint16(np.around(circles))
        x, y, r = circles[0, 0]
        
        # Create a mask for the circle
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(mask, (x, y), r, (255, 255, 255), -1)
        
        # Apply the mask to the image
        roi = cv2.bitwise_and(image, image, mask=mask)
        
        # Crop the ROI with some padding
        padding = 20
        x1 = max(0, x - r - padding)
        y1 = max(0, y - r - padding)
        x2 = min(image.shape[1], x + r + padding)
        y2 = min(image.shape[0], y + r + padding)
        
        roi = roi[y1y2, x1x2]
        
        # Resize to a standard size
        roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
        
        return roi
    else
        # If no circles are detected, try alternative approach
        # Find the brightest region (likely the optic disc)
        threshold = np.max(enhanced)  0.8
        _, thresh = cv2.threshold(enhanced, threshold, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours
            # Find the largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Add padding
            padding = 20
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)
            
            # Crop ROI
            roi = image[y1y2, x1x2]
            
            # Resize to standard size
            roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
            
            return roi
        else
            # If no contours found, resize the entire image
            return cv2.resize(image, (IMG_SIZE, IMG_SIZE))

# ====================== FEATURE EXTRACTION ======================

def fdct(image, alpha=FDCT_ALPHA)
    
    Apply Fractional Discrete Cosine Transform (FDCT) to an image.
    
    # Convert to grayscale if needed
    if len(image.shape) == 3
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else
        gray = image.copy()
    
    # Apply DCT
    dct_coeffs = dct(dct(gray.T, norm='ortho').T, norm='ortho')
    
    # Apply fractional power
    fractional_dct = np.power(np.abs(dct_coeffs), alpha)  np.exp(1j  np.angle(dct_coeffs))
    
    # Return the magnitude of the FDCT coefficients
    return np.abs(fractional_dct)

def extract_gabor_features(image)
    
    Extract Gabor Wavelet features from an image.
    
    # Convert to grayscale if needed
    if len(image.shape) == 3
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else
        gray = image.copy()
    
    # Define Gabor filter parameters
    filters = []
    ksize = 9  # Kernel size
    for theta in range(0, 180, 30)  # 6 orientations
        for sigma in (1, 3, 5)  # 3 sigma values
            for frequency in (0.1, 0.3, 0.5)  # 3 frequencies
                kern = cv2.getGaborKernel((ksize, ksize), sigma, theta  np.pi180, frequency, 0.5, 0, ktype=cv2.CV_32F)
                kern = 1.5kern.sum()
                filters.append(kern)
    
    # Apply filters and collect responses
    gabor_responses = []
    for kern in filters
        fimg = cv2.filter2D(gray, cv2.CV_8UC3, kern)
        gabor_responses.append(fimg)
    
    # Concatenate all responses
    gabor_features = np.concatenate([resp.flatten() for resp in gabor_responses])
    
    return gabor_features

# ====================== FEATURE REDUCTION ======================

def reduce_features_pca_lda(features, labels, n_components_pca=PCA_COMPONENTS, n_components_lda=N_COMPONENTS_LDA)
    
    Reduce feature dimensionality using PCA followed by LDA.
    
    # Standardize features
    scaler = StandardScaler()
    features_std = scaler.fit_transform(features)
    
    # Apply PCA
    pca = PCA(n_components=n_components_pca)
    features_pca = pca.fit_transform(features_std, labels)
    
    # Apply LDA
    lda = LinearDiscriminantAnalysis(n_components=n_components_lda)
    features_lda = lda.fit_transform(features_pca, labels)
    
    return features_lda, pca, lda, scaler

# ====================== FEATURE SELECTION ======================

def ncgv_feature_selection(features, labels, n_features=100)
    
    Apply Neighborhood Component Selection Vector (NCSV) method to select significant features.
    
    # Use Random Forest for feature importance
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(features, labels)
    
    # Get feature importances
    importances = clf.feature_importances_
    
    # Select top features
    indices = np.argsort(importances)[-1][n_features]
    selected_features = features[, indices]
    
    return selected_features, indices

def imgwo_optimization(features, labels, n_features=100, iterations=IMGWO_ITERATIONS, wolves=IMGWO_WOLVES)
    
    Apply Improved Grey Wolf Optimizer (IMGWO) for feature selection.
    
    # Define fitness function
    def fitness_function(position)
        # Convert binary vector to selected features
        selected_features = features[, position.astype(bool)]
        
        # Skip if no features are selected
        if selected_features.shape[1] == 0
            return 0
        
        # Evaluate using a simple classifier
        clf = RandomForestClassifier(n_estimators=10, random_state=42)
        clf.fit(selected_features, labels)
        score = clf.score(selected_features, labels)
        
        return score
    
    # Initialize random positions (binary vectors indicating feature selection)
    positions = np.random.randint(0, 2, (wolves, features.shape[1]))
    
    # Initialize alpha, beta, and delta positions (best solutions)
    alpha_pos = positions[0].copy()
    beta_pos = positions[1].copy()
    delta_pos = positions[2].copy()
    
    # Initialize best scores
    alpha_score = fitness_function(alpha_pos)
    beta_score = fitness_function(beta_pos)
    delta_score = fitness_function(delta_pos)
    
    # Main loop
    for iteration in range(iterations)
        # Update a parameter (linearly decreased from 2 to 0)
        a = 2 - iteration  (2  iterations)
        
        # Update each wolf's position
        for i in range(wolves)
            # Update position based on alpha, beta, and delta
            for j in range(features.shape[1])
                # Calculate distance to alpha
                r1 = random.random()
                r2 = random.random()
                
                A1 = 2  a  r1 - a
                C1 = 2  r2
                
                D_alpha = abs(C1  alpha_pos[j] - positions[i, j])
                X1 = alpha_pos[j] - A1  D_alpha
                
                # Calculate distance to beta
                r1 = random.random()
                r2 = random.random()
                
                A2 = 2  a  r1 - a
                C2 = 2  r2
                
                D_beta = abs(C2  beta_pos[j] - positions[i, j])
                X2 = beta_pos[j] - A2  D_beta
                
                # Calculate distance to delta
                r1 = random.random()
                r2 = random.random()
                
                A3 = 2  a  r1 - a
                C3 = 2  r2
                
                D_delta = abs(C3  delta_pos[j] - positions[i, j])
                X3 = delta_pos[j] - A3  D_delta
                
                # Update position
                positions[i, j] = (X1 + X2 + X3)  3
                
                # Apply sigmoid function to get binary value
                sigmoid = 1  (1 + np.exp(-positions[i, j]))
                
                if sigmoid  0.5
                    positions[i, j] = 1
                else
                    positions[i, j] = 0
            
            # Evaluate fitness
            current_score = fitness_function(positions[i])
            
            # Update alpha, beta, and delta
            if current_score  alpha_score
                delta_score = beta_score
                delta_pos = beta_pos.copy()
                beta_score = alpha_score
                beta_pos = alpha_pos.copy()
                alpha_score = current_score
                alpha_pos = positions[i].copy()
            elif current_score  beta_score
                delta_score = beta_score
                delta_pos = beta_pos.copy()
                beta_score = current_score
                beta_pos = positions[i].copy()
            elif current_score  delta_score
                delta_score = current_score
                delta_pos = positions[i].copy()
        
        # Print progress
        if iteration % 10 == 0
            print(fIteration {iteration}{iterations}, Best Score {alpha_score.4f})
    
    # Return the best features
    selected_features = features[, alpha_pos.astype(bool)]
    
    return selected_features, alpha_pos

# ====================== MODEL TRAINING ======================

class ELM
    def __init__(self, hidden_units=ELM_HIDDEN_UNITS, activation='sigmoid')
        self.hidden_units = hidden_units
        self.activation = activation
        self.weights = None
        self.biases = None
        self.beta = None
        
    def _activation_function(self, x)
        if self.activation == 'sigmoid'
            return 1.0  (1.0 + np.exp(-x))
        elif self.activation == 'relu'
            return np.maximum(0, x)
        elif self.activation == 'tanh'
            return np.tanh(x)
        else
            return 1.0  (1.0 + np.exp(-x))  # Default to sigmoid
    
    def fit(self, X, y)
        # Initialize random weights and biases
        input_size = X.shape[1]
        self.weights = np.random.randn(input_size, self.hidden_units)
        self.biases = np.random.randn(self.hidden_units)
        
        # Calculate hidden layer output
        H = self._activation_function(np.dot(X, self.weights) + self.biases)
        
        # Calculate output weights using Moore-Penrose pseudoinverse
        H_pinv = np.linalg.pinv(H)
        self.beta = np.dot(H_pinv, y)
        
        return self
    
    def predict(self, X)
        # Calculate hidden layer output
        H = self._activation_function(np.dot(X, self.weights) + self.biases)
        
        # Calculate output
        y_pred = np.dot(H, self.beta)
        
        # Convert to binary predictions
        y_pred_binary = (y_pred  0.5).astype(int)
        
        return y_pred_binary, y_pred
    
    def decision_function(self, X)
        # Calculate hidden layer output
        H = self._activation_function(np.dot(X, self.weights) + self.biases)
        
        # Calculate output
        y_pred = np.dot(H, self.beta)
        
        return y_pred

# ====================== EXPLAINABILITY ======================

def generate_explanation(image, model, pca, lda, scaler, feature_extractor)
    
    Generate visual explanations for model predictions.
    
    # Convert to grayscale if needed
    if len(image.shape) == 3
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else
        gray = image.copy()
    
    # Create a heatmap
    h, w = gray.shape
    heatmap = np.zeros((h, w))
    
    # Define patch size
    patch_size = PATCH_SIZE
    
    # Iterate over patches
    for i in range(0, h, patch_size)
        for j in range(0, w, patch_size)
            # Extract patch
            patch = gray[ii+patch_size, jj+patch_size]
            
            # Skip if patch is too small
            if patch.size == 0
                continue
            
            # Resize patch to standard size
            patch = cv2.resize(patch, (IMG_SIZE, IMG_SIZE))
            
            # Extract features
            patch_features = feature_extractor(patch)
            
            # Apply PCA and LDA transformation
            patch_features_pca = pca.transform(patch_features.reshape(1, -1))
            patch_features_lda = lda.transform(patch_features_pca)
            
            # Get prediction score
            score = model.decision_function(patch_features_lda.reshape(1, -1))[0]
            
            # Update heatmap
            heatmap[ii+patch_size, jj+patch_size] = score
    
    # Normalize heatmap
    heatmap = (heatmap - heatmap.min())  (heatmap.max() - heatmap.min())
    
    # Apply Gaussian smoothing for better visualization
    heatmap = ndimage.gaussian_filter(heatmap, sigma=5)
    
    # Apply colormap
    heatmap_colored = plt.cm.jet(heatmap)[, , 3]
    
    # Convert to uint8
    heatmap_colored = (heatmap_colored  255).astype(np.uint8)
    
    # Resize heatmap to match image size
    heatmap_colored = cv2.resize(heatmap_colored, (w, h))
    
    # Blend heatmap with original image
    blended = cv2.addWeighted(image, 0.7, heatmap_colored, 0.3, 0)
    
    return blended, heatmap

# ====================== HELPER FUNCTIONS ======================

def load_images_from_folder(folder, label, max_images=None)
    
    Load images from a folder and assign labels.
    
    images = []
    labels = []
    
    count = 0
    for filename in os.listdir(folder)
        if max_images is not None and count = max_images
            break
            
        img_path = os.path.join(folder, filename)
        if os.path.isfile(img_path)
            img = cv2.imread(img_path)
            if img is not None
                images.append(img)
                labels.append(label)
                count += 1
    
    return images, labels

def preprocess_images(images)
    
    Preprocess a list of images.
    
    processed_images = []
    
    for img in images
        # Extract ROI
        roi = extract_roi(img)
        processed_images.append(roi)
    
    return processed_images

def extract_features_batch(images)
    
    Extract features from a batch of images.
    
    features = []
    
    for img in images
        # Apply FDCT
        fdct_features = fdct(img)
        
        # Extract Gabor features
        gabor_features = extract_gabor_features(img)
        
        # Concatenate features
        combined_features = np.concatenate([fdct_features.flatten(), gabor_features])
        
        features.append(combined_features)
    
    return np.array(features)

# ====================== TRAINING PHASE (OFFLINE LEARNING) ======================

# Define paths to image folders
# Update these paths to match your data structure
glaucoma_folder = dataglaucoma
healthy_folder = datahealthy

# Check if folders exist
if not os.path.exists(glaucoma_folder) or not os.path.exists(healthy_folder)
    print(Error Training folders not found. Please update the paths.)
    exit()

# Create directories if they don't exist
os.makedirs(models, exist_ok=True)
os.makedirs(results, exist_ok=True)

# Load images
print(Loading images...)
glaucoma_images, glaucoma_labels = load_images_from_folder(glaucoma_folder, 1, max_images=100)  # 1 for glaucoma
healthy_images, healthy_labels = load_images_from_folder(healthy_folder, 0, max_images=100)     # 0 for healthy

# Combine datasets
images = glaucoma_images + healthy_images
labels = glaucoma_labels + healthy_labels

# Convert to numpy arrays
labels = np.array(labels)

# Preprocess images
print(Preprocessing images...)
processed_images = preprocess_images(images)

# Extract features
print(Extracting features...)
features = extract_features_batch(processed_images)

# Split data for training and validation
X_train, X_val, y_train, y_val = train_test_split(features, labels, test_size=0.2, random_state=42, stratify=labels)

# Reduce features using PCA and LDA
print(Reducing features...)
X_train_lda, pca, lda, scaler = reduce_features_pca_lda(X_train, y_train)
X_val_lda = lda.transform(pca.transform(scaler.transform(X_val)))

# Apply feature selection using NCSV and IMGWO
print(Selecting features...)
X_train_selected, selected_indices = ncgv_feature_selection(X_train_lda, y_train)
X_train_selected, _ = imgwo_optimization(X_train_selected, y_train)

# Apply the same selection to validation data
X_val_selected = X_val_lda[, selected_indices]

# Train ELM model
print(Training ELM model...)
elm = ELM()
elm.fit(X_train_selected, y_train)

# Validate model
print(Validating model...)
y_pred, _ = elm.predict(X_val_selected)
accuracy = accuracy_score(y_val, y_pred)
print(fValidation Accuracy {accuracy.4f})

# Print classification report
print(nClassification Report)
print(classification_report(y_val, y_pred, target_names=[Healthy, Glaucoma]))

# Plot confusion matrix
cm = confusion_matrix(y_val, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=[Healthy, Glaucoma], yticklabels=[Healthy, Glaucoma])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig('resultsconfusion_matrix.png')
plt.close()

# Save model
print(Saving model...)
import pickle
with open('modelsglaucoma_detection_model.pkl', 'wb') as f
    pickle.dump((elm, pca, lda, scaler, selected_indices), f)

# ====================== PREDICTION PHASE (ONLINE TESTING) ======================

# Define path to test image
test_image_path = datatesttest_image.jpg

# Check if test image exists
if not os.path.exists(test_image_path)
    print(Test image not found. Skipping prediction step.)
else
    print(nTesting on a single image...)
    test_image = cv2.imread(test_image_path)
    
    if test_image is not None
        # Make prediction
        def feature_extractor(x)
            fdct = fdct(x)
            gabor = extract_gabor_features(x)
            return np.concatenate([fdct.flatten(), gabor])
        
        class_label, score, explanation, heatmap = predict_image(test_image, elm, pca, lda, scaler, selected_indices, feature_extractor)
        
        # Display results
        print(fnPrediction {class_label})
        print(fConfidence Score {score.4f})
        
        # Save visualization
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.imshow(cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB))
        plt.title('Original Image')
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        plt.imshow(heatmap, cmap='jet')
        plt.title('Heatmap')
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        plt.imshow(cv2.cvtColor(explanation, cv2.COLOR_BGR2RGB))
        plt.title('Explanation')
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('resultsprediction_explanation.png')
        plt.close()
        
        print(Visualization saved as 'resultsprediction_explanation.png')
    else
        print(Error Could not load test image.)

def predict_image(image, model, pca, lda, scaler, selected_indices, feature_extractor)
    
    Predict if a fundus image shows glaucoma or is healthy.
    
    # Preprocess image
    roi = extract_roi(image)
    
    # Extract features
    fdct_features = fdct(roi)
    gabor_features = extract_gabor_features(roi)
    combined_features = np.concatenate([fdct_features.flatten(), gabor_features])
    
    # Apply PCA and LDA transformation
    features_pca = pca.transform(combined_features.reshape(1, -1))
    features_lda = lda.transform(features_pca)
    
    # Apply feature selection
    features_selected = features_lda[, selected_indices]
    
    # Make prediction
    y_pred, y_score = model.predict(features_selected)
    
    # Generate explanation
    explanation, heatmap = generate_explanation(image, model, pca, lda, scaler, feature_extractor)
    
    # Determine class label
    class_label = Glaucoma if y_pred[0] == 1 else Healthy
    
    return class_label, y_score[0], explanation, heatmap
