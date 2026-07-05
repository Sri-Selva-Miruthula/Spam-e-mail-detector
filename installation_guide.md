# Installation & Setup Guide 🛠️

Follow these steps to set up the project on your local machine.

## 1. Prerequisites
- Python 3.8 or higher installed on your system.
- Basic knowledge of terminal/command prompt.

## 2. Environment Setup
It is recommended to use a virtual environment:
```bash
# Create virtual environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

## 3. Install Dependencies
Run the following command to install all required libraries:
```bash
pip install -r requirements.txt
```

## 4. Download Dataset
The dataset is included in the `dataset/` folder. If you need to refresh it:
```bash
python download_data.py
```

## 5. Train the Model
To generate the visualizations and the trained model file (`model.pkl`):
```bash
python train_model.py
```

## 6. Launch the Application
Run the Streamlit server:
```bash
streamlit run streamlit_app.py
```

Now open your browser and navigate to `http://localhost:8501`.
