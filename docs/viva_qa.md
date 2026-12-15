# Viva Questions and Answers

1. **What problem does this project solve?**
   It analyzes how measurable academic habits (attendance, study hours, assignment average, and previous scores) relate to final exam marks and provides a statistical score estimate with an uncertainty range.

2. **Why did you choose regression instead of classification as the primary ML task?**
   Final exam marks are continuous numeric values (0-100). Predicting the exact score first preserves granularity, and we derive the performance category (`Excellent`, `Good`, `Average`, `Needs Improvement`) from the predicted score.

3. **Which features are used to train the ML model, and why?**
   Only `attendance`, `study_hours`, `assignment_avg`, and `previous_score`. Subject scores are excluded so they cannot leak target-correlated exam performance into the predictor.

4. **Why are subject scores generated from a latent ability factor instead of from `final_score`?**
   Generating subject scores from `final_score` would create circular correlation. Deriving both from a shared latent ability factor with independent noise mirrors real academic data.

5. **What is data leakage, and how did you prevent it?**
   Data leakage happens when information from the test set influences training (for example, fitting a scaler or imputer on the full dataset before splitting). We prevent it by placing `SimpleImputer` and `StandardScaler` inside a scikit-learn `Pipeline` fitted only on the training split.

6. **Why do you use a train-test split?**
   To evaluate how well the trained model generalizes to unseen students rather than memorizing the training data.

7. **What is 5-fold cross-validation, and why use it alongside a test set?**
   In 5-fold CV, the training set is split into 5 equal parts; the model trains on 4 parts and validates on 1 part, rotating 5 times. It gives a stable estimate of model performance before touching the held-out test set.

8. **What does R-squared ($R^2$) measure?**
   $R^2$ is the proportion of variance in the target variable (`final_score`) explained by the model's features. Our best model achieves $R^2 = 0.8061$, meaning it explains about 80.6% of score variance.

9. **What is the difference between MAE, MSE, and RMSE?**
   MAE is the average absolute error in score points; MSE averages squared errors (penalizing large mistakes heavily); RMSE is the square root of MSE, bringing the error back to the same unit as the target (percentage points).

10. **Why do you display an estimated range (prediction +/- RMSE) instead of a single number?**
    Statistical models have residual error. Showing `predicted_score +/- test_rmse` communicates uncertainty honestly so users do not treat a point estimate as an exact guarantee.

11. **Why did Linear Regression outperform Random Forest on this dataset?**
    The underlying relationship between the four predictors and `final_score` is largely additive and smooth. Linear and Ridge regression capture linear trends directly without overfitting noise, whereas tree ensembles approximate smooth slopes with step functions.

12. **How does Ridge Regression differ from Ordinary Linear Regression?**
    Ridge adds an L2 penalty ($\alpha \sum w_i^2$) to the loss function, shrinking large coefficients to reduce variance when predictors are correlated (multicollinearity).

13. **Why did you standardize features with `StandardScaler`?**
    `study_hours` is on a 0-10 scale while `attendance` and scores are on a 0-100 scale. Scaling to zero mean and unit variance ensures Ridge regularization penalizes all features fairly and makes linear coefficients comparable.

14. **How does `RandomForestRegressor` work?**
    It builds an ensemble of decision trees on bootstrap samples of the training data and averages their predictions to reduce variance and overfitting.

15. **What is overfitting, and how do you check for it?**
    Overfitting occurs when a model memorizes training noise and performs poorly on unseen data. We check for it by comparing 5-fold CV scores against held-out test scores and limiting Random Forest depth (`max_depth=8`, `min_samples_leaf=4`).

16. **How did you handle missing values in `data_cleaning.py`?**
    We used median imputation for numeric columns because the median is robust to skewed distributions and outliers, unlike the mean.

17. **How did you detect outliers, and why did you flag them instead of deleting them?**
    We used the Interquartile Range (IQR) rule ($Q_1 - 1.5 \times \text{IQR}$ to $Q_3 + 1.5 \times \text{IQR}$). We flagged them (`is_outlier`) rather than deleting them because extreme scores can represent genuine high or low performers.

18. **Why does `data_cleaning.py` clip values to domain bounds?**
    Values like attendance > 100% or study hours > 24 are physically impossible and usually indicate entry errors; clipping keeps them within valid limits.

19. **What is Pearson correlation, and what did EDA show?**
    Pearson $r$ measures linear association from -1 to +1. Our predictors show moderate positive correlation with each other ($0.48 - 0.57$) and stronger positive correlation with `final_score` ($0.68 - 0.76$).

20. **Why did you avoid pie charts and 3D charts in `visualization.py`?**
    Human perception compares lengths and positions on a 2D axis much more accurately than angles or 3D perspective, which distort values.

21. **Why is business logic separated from `app.py`?**
    Keeping cleaning, analysis, ML, and reporting in `modules/` makes the code modular, reusable, and testable with `pytest` without running the Streamlit server.

22. **What is the difference between `@st.cache_data` and `@st.cache_resource` in Streamlit?**
    `@st.cache_data` caches serializable data objects like DataFrames, while `@st.cache_resource` caches shared non-serializable resources like loaded ML models across reruns.

23. **How does CSV upload validation protect the dashboard?**
    `validate_dataframe` checks that all required columns exist, contain numeric values, and fall within valid domain bounds (0-100 for percentages/scores, 0-24 for study hours), raising specific `DataValidationError` messages.

24. **Why did you use `joblib` instead of `pickle` for saving the model?**
    `joblib` is optimized for Python objects containing large NumPy arrays (such as scikit-learn models) and is the standard persistence tool recommended by scikit-learn.

25. **Why is `random_state=42` set across data generation, splitting, and models?**
    Fixing the random seed guarantees reproducibility so anyone running the pipeline gets the exact same dataset, split, and metrics.

26. **What do the residual plot and predicted-vs-actual plot tell us?**
    A random cloud of residuals centered around zero indicates the model captured the main trend without systematic bias. Points clustered near the $y = x$ diagonal in predicted-vs-actual confirm good fit.

27. **How are Pandas `groupby` and `pd.cut` used in attendance analysis?**
    `pd.cut` bins continuous `attendance` into four institutional bands (`Below 60%`, `60-74%`, `75-89%`, `90-100%`), and `groupby` computes student counts, mean scores, and pass rates per band.

28. **How would you adapt this project to the real UCI Student Performance dataset?**
    Use `load_uci_dataset` in `generate_data.py`, which reads semicolon-separated `student-mat.csv`, converts `absences` to attendance percentage, maps `studytime` buckets to hours, and scales `G1`, `G2`, `G3` from 0-20 to 0-100.

29. **What are the main limitations of this system?**
    Synthetic data reflects controlled assumptions, the feature set omits socioeconomic or psychological factors, and predictions are statistical estimates rather than deterministic guarantees.

30. **What ethical safeguard is built into the application?**
    Both the prediction result card and the PDF report state clearly that predictions must not be used for official grading or disciplinary decisions.

31. **Why did Random Forest outperform Linear Regression on the real UCI dataset (`R² = 0.8396` vs `0.7961`) while Linear Regression won on the synthetic dataset?**
    The synthetic dataset models `final_score` with smooth additive feature weights, which Linear Regression fits directly. The real UCI dataset contains nonlinear patterns (such as zero-score dropouts where `G3 = 0` despite non-zero `G1`/`G2`), which tree splits capture better.

32. **How does the Next.js frontend run on Vercel without a separate Python server?**
    We exported the trained `StandardScaler` + `LinearRegression` weights and cleaned cohort snapshot to `frontend/lib/cohort-snapshot.json` and implemented native Next.js Route Handlers under `frontend/app/api/`, reproducing the exact Python predictions in TypeScript.
