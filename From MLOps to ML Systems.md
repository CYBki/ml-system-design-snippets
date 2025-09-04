# From MLOps to ML Systems with Feature/Training/Inference Pipelines

---

## TL;DR
- Existing MLOps approaches are often **“kitchen-sink” architectures** — overly complex and hard to implement.  
- A simpler and more effective mental map: design ML systems as **Feature / Training / Inference (FTI) Pipelines**.  
- FTI Approach:  
  - **Feature Pipelines**: Generate features from raw data → store in feature store.  
  - **Training Pipelines**: Read features → train model → store in model registry.  
  - **Inference Pipelines**: Use trained model + new features → make predictions.  
- Works for both batch and real-time ML systems.  
- Enables faster MVPs, iterative improvements, and best practices (testing, versioning, monitoring).  

---

## 1. Pre-MLOps
- Early ML systems = “train a model and ship it quickly.”  
- Google’s 2015 **Hidden Technical Debt in ML Systems** showed ML systems are much more than models.  
- Batch systems (e.g., Spotify Weekly) vs. Real-time systems (e.g., TikTok) required very different architectures.  

---

## 2. Kitchen-Sink Mental Maps
- In 2020, Google, Databricks, etc. published large “MLOps maps” including everything: dev/prod, staging, validation, tuning.  
- These were too complex, hard to learn, and made collaboration across teams harder.  

---

## 3. Rethinking ML Systems
- At the core: ML **pipelines**.  
- Pipelines feed data, automate retraining, monitor, and ensure repeatability.  
- **FTI pipelines** give clear separation of concerns and team responsibilities.  

---

## 4. Unified Architecture (FTI Pipelines)
- **Feature Pipeline**: batch/streaming → produce features → Feature Store.  
- **Training Pipeline**: features → train model → Model Registry.  
- **Inference Pipeline**: features + trained model → batch or real-time predictions.  

**Advantages:**  
- Modular, independent pipelines.  
- Technology flexibility: Spark, Beam, DBT, Python, SQL, Airflow, Modal, Kubernetes.  
- Unified map for both batch & real-time ML.  
- Consistency via Feature Store + Model Registry.  

---

## 5. Fundamental Principles of MLOps
- **Automated Testing**: unit tests, data validation (Great Expectations), A/B tests.  
- **Versioning**: features + models versioned together.  
- **Monitoring**: feature drift, target changes, bias, model performance.  

👉 Core definition: **MLOps = Automated Testing + Versioning + Monitoring of ML artifacts**  

---

## 6. Example ML Systems (Built with FTI Pipelines)

### Batch ML Systems
- ⚡ Electricity Demand Prediction
- 🏀 NBA Game Prediction  
- ⚽ Premier League Score Prediction 
- 🔄 Churn Prediction  

### Real-Time ML Systems
- 💳 Online Credit Card Fraud  
- 📈 Crypto Price Prediction
- 🏦 Loan Application Approval 

---

## 7. Summary
- **FTI Pipelines** (Feature / Training / Inference) provide a clean, modular mental map for ML systems.  
- Reduce cognitive load, clarify team boundaries, unify batch & real-time ML.  
- Supports rapid MVP development, iterative improvements, and robust MLOps practices.  
- Proven in hundreds of ML systems built by practitioners and students.  

---
