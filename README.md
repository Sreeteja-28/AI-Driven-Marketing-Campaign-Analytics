# AI-Driven Marketing Campaign Analytics

Welcome to the team! This is the Python enterprise implementation of our **AI-Driven Marketing Campaign Analytics** platform.

This codebase is structured according to our design specifications and matches the end-to-end data flow:
1. **Data Ingestion & Preparation** (Pandas & SQLite/Oracle DB)
2. **Customer Segmentation** (Scikit-Learn K-Means Clustering)
3. **Predictive Analytics** (Regression Campaign Predictions Model)
4. **NLP Analysis** (Sentiment classification)
5. **GenAI Insights** (GPT-4 API Integration)
6. **Dashboard Interface** (Streamlit & Plotly)

---

## 🛠️ Prerequisites & Setup

Ensure you have **Python 3.9 or higher** installed on your system.

### 1. Install Dependencies
Open your command terminal inside this folder and run:
```bash
pip install -r requirements.txt
```

### 2. Startup Dashboard
Launch the interactive web client server using Streamlit:
```bash
streamlit run app.py
```
This will automatically open your web browser to:
🌐 **`http://localhost:8501`**

---

## 🔌 Database Integration

This application runs dual-database pipelines using `oracledb` and `sqlite3`:

* **Oracle Database (Production Mode)**: 
  Tick the **"Connect to Oracle Database"** checkbox in the sidebar. Enter your connection credentials (Host, Port, SID, Username, Password). The system will initialize schemas and fetch/store campaign data dynamically.
* **SQLite (Local Fallback)**:
  If the connection parameters are left empty or connection tests fail, the app falls back to a local SQLite database (`marketing_data.db`) automatically, which compiles and seeds sample data immediately for testing.

---

## 🧠 OpenAI GPT-4 Integration

* Paste your OpenAI API Key into the **"OpenAI GPT-4 API Key"** input field in the sidebar.
* **Simulation Fallback**: If no API key is specified, the application uses local heuristic templates to mimic GPT-4 copywriting, meaning the application is fully functional out-of-the-box.

---

## 📁 File Structure Brief

* `requirements.txt`: Package dependencies checklist.
* `database.py`: Controls database connections, seeds initial rows, and manages transaction executions.
* `simulator.py`: Implements machine learning models (Scikit-Learn K-Means), prediction rules, and GPT-4 API calls.
* `app.py`: Standard dashboard views and layout controls.
