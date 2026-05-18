"""
Навчання та оптимізація трьох моделей виявлення фішингу.

Реалізовано три класифікатори:
  1. Random Forest (scikit-learn)  — ансамбль дерев рішень
  2. XGBoost                       — градієнтний бустинг
  3. MLP (Keras)                   — глибока нейронна мережа

Для класичних моделей використовується GridSearchCV з 5-fold крос-валідацією.
Для нейронної мережі — ручний пошук по сітці гіперпараметрів зі стратифікованим
розбиттям train/validation.

Оцінка моделей виконується за метриками: Accuracy, Precision, Recall,
F1-score, ROC-AUC. Зберігаються:
  - Навчені моделі (.joblib, .keras)
  - Метрики (results/metrics.json, results/comparison_table.csv)
  - Графіки: ROC-криві, матриці плутанини, важливість ознак
"""

import json
import os
import warnings
from pathlib import Path
from time import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

# Налаштування TensorFlow ДО імпорту
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf  # noqa: E402
from tensorflow.keras.callbacks import EarlyStopping  # noqa: E402
from tensorflow.keras.layers import Dense, Dropout, Input  # noqa: E402
from tensorflow.keras.models import Sequential  # noqa: E402

tf.random.set_seed(42)
np.random.seed(42)


# -------------------- Конфігурація --------------------
DATA_PATH = Path('../data/phishing_dataset.csv')
MODELS_DIR = Path('../models')
RESULTS_DIR = Path('../results')
PLOTS_DIR = RESULTS_DIR / 'plots'

for d in (MODELS_DIR, RESULTS_DIR, PLOTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 100


# -------------------- Завантаження даних --------------------
def load_data():
    print('=' * 70)
    print('1. ЗАВАНТАЖЕННЯ ТА ПІДГОТОВКА ДАНИХ')
    print('=' * 70)

    df = pd.read_csv(DATA_PATH)
    print(f'Розмір датасету:        {df.shape}')
    print(f'Кількість ознак:        {df.shape[1] - 1}')

    X = df.drop('Result', axis=1)
    y = df['Result']
    # Перекодуємо мітки: -1 (легітимний) -> 0,  1 (фішинг) -> 1
    y_binary = (y == 1).astype(int)

    print(f'Легітимних (клас 0):    {(y_binary == 0).sum()}')
    print(f'Фішингових (клас 1):    {(y_binary == 1).sum()}')
    print(f'Дисбаланс класів:       {(y_binary == 1).mean():.3f}')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_binary,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_binary,
    )
    print(f'Train: {X_train.shape},  Test: {X_test.shape}')
    print()
    return X_train, X_test, y_train, y_test, X.columns.tolist()


# -------------------- 1. Random Forest --------------------
def train_random_forest(X_train, y_train):
    print('=' * 70)
    print('2. RANDOM FOREST — GridSearchCV')
    print('=' * 70)

    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'max_features': ['sqrt'],
    }
    print(f'Простір пошуку: {np.prod([len(v) for v in param_grid.values()])} комбінацій')
    print(f'Крос-валідація: {CV_FOLDS}-fold')

    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    grid = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=CV_FOLDS,
        scoring='f1',
        n_jobs=-1,
        verbose=0,
    )

    t0 = time()
    grid.fit(X_train, y_train)
    elapsed = time() - t0

    print(f'\nЧас навчання:           {elapsed:.1f} с')
    print(f'Найкращі гіперпараметри:')
    for k, v in grid.best_params_.items():
        print(f'  {k}: {v}')
    print(f'Найкращий F1 (CV):      {grid.best_score_:.4f}')
    print()

    return grid.best_estimator_, grid.best_params_, elapsed


# -------------------- 2. XGBoost --------------------
def train_xgboost(X_train, y_train):
    print('=' * 70)
    print('3. XGBoost — GridSearchCV')
    print('=' * 70)

    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 6, 9],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [1.0],
    }
    print(f'Простір пошуку: {np.prod([len(v) for v in param_grid.values()])} комбінацій')

    xgb = XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric='logloss',
        n_jobs=-1,
        verbosity=0,
    )
    grid = GridSearchCV(
        estimator=xgb,
        param_grid=param_grid,
        cv=CV_FOLDS,
        scoring='f1',
        n_jobs=-1,
        verbose=0,
    )

    t0 = time()
    grid.fit(X_train, y_train)
    elapsed = time() - t0

    print(f'\nЧас навчання:           {elapsed:.1f} с')
    print(f'Найкращі гіперпараметри:')
    for k, v in grid.best_params_.items():
        print(f'  {k}: {v}')
    print(f'Найкращий F1 (CV):      {grid.best_score_:.4f}')
    print()

    return grid.best_estimator_, grid.best_params_, elapsed


# -------------------- 3. MLP (Keras) --------------------
def build_mlp(input_dim, hidden_units, dropout, learning_rate):
    """Будує MLP з заданою архітектурою."""
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(hidden_units[0], activation='relu'),
        Dropout(dropout),
        Dense(hidden_units[1], activation='relu'),
        Dropout(dropout),
        Dense(hidden_units[2], activation='relu'),
        Dense(1, activation='sigmoid'),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy'],
    )
    return model


def train_mlp(X_train, y_train):
    print('=' * 70)
    print('4. MLP (Keras) — Пошук по сітці гіперпараметрів')
    print('=' * 70)

    # Масштабування ознак для нейронної мережі
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Розбиття на train/val для пошуку гіперпараметрів
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_scaled, y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    param_grid = [
        {'hidden_units': (64, 32, 16),  'dropout': 0.2, 'learning_rate': 0.001, 'batch_size': 128},
        {'hidden_units': (128, 64, 32), 'dropout': 0.3, 'learning_rate': 0.001, 'batch_size': 128},
        {'hidden_units': (256, 128, 64),'dropout': 0.3, 'learning_rate': 0.001, 'batch_size': 128},
        {'hidden_units': (128, 64, 32), 'dropout': 0.2, 'learning_rate': 0.0005,'batch_size': 64},
    ]
    print(f'Простір пошуку:         {len(param_grid)} конфігурацій')

    best_f1 = -1.0
    best_params = None
    best_model = None
    t0 = time()

    early_stop = EarlyStopping(
        monitor='val_loss', patience=6, restore_best_weights=True, verbose=0,
    )

    for i, params in enumerate(param_grid, 1):
        print(f'\n  [{i}/{len(param_grid)}] {params}')
        model = build_mlp(
            input_dim=X_tr.shape[1],
            hidden_units=params['hidden_units'],
            dropout=params['dropout'],
            learning_rate=params['learning_rate'],
        )
        model.fit(
            X_tr, y_tr,
            validation_data=(X_val, y_val),
            epochs=40,
            batch_size=params['batch_size'],
            callbacks=[early_stop],
            verbose=0,
        )
        y_pred = (model.predict(X_val, verbose=0) > 0.5).astype(int).ravel()
        f1 = f1_score(y_val, y_pred)
        print(f'      val F1: {f1:.4f}')

        if f1 > best_f1:
            best_f1 = f1
            best_params = params
            best_model = model

    elapsed = time() - t0

    # Перенавчання найкращої моделі на повному train
    print(f'\nПеренавчання найкращої моделі на повному тренувальному наборі...')
    final_model = build_mlp(
        input_dim=X_train_scaled.shape[1],
        hidden_units=best_params['hidden_units'],
        dropout=best_params['dropout'],
        learning_rate=best_params['learning_rate'],
    )
    # Внутрішній val для early stopping
    X_tr2, X_val2, y_tr2, y_val2 = train_test_split(
        X_train_scaled, y_train,
        test_size=0.15, random_state=RANDOM_STATE, stratify=y_train,
    )
    final_model.fit(
        X_tr2, y_tr2,
        validation_data=(X_val2, y_val2),
        epochs=60,
        batch_size=best_params['batch_size'],
        callbacks=[early_stop],
        verbose=0,
    )

    print(f'\nЧас навчання:           {elapsed:.1f} с')
    print(f'Найкращі гіперпараметри:')
    for k, v in best_params.items():
        print(f'  {k}: {v}')
    print(f'Найкращий F1 (val):     {best_f1:.4f}')
    print()

    return final_model, scaler, best_params, elapsed


# -------------------- Оцінка --------------------
def evaluate_model(model, X_test, y_test, scaler=None, model_name='', is_keras=False):
    if scaler is not None:
        X_eval = scaler.transform(X_test)
    else:
        X_eval = X_test

    if is_keras:
        y_proba = model.predict(X_eval, verbose=0).ravel()
        y_pred = (y_proba > 0.5).astype(int)
    else:
        y_pred = model.predict(X_eval)
        y_proba = model.predict_proba(X_eval)[:, 1]

    metrics = {
        'accuracy':  accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall':    recall_score(y_test, y_pred),
        'f1_score':  f1_score(y_test, y_pred),
        'roc_auc':   roc_auc_score(y_test, y_proba),
    }
    cm = confusion_matrix(y_test, y_pred)

    return metrics, cm, y_proba


# -------------------- Візуалізація --------------------
def plot_roc_curves(roc_data, save_path):
    plt.figure(figsize=(8, 6))
    colors = ['#2E86AB', '#E63946', '#06A77D']
    for (name, y_true, y_proba), color in zip(roc_data, colors):
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        plt.plot(fpr, tpr, color=color, lw=2.2,
                 label=f'{name} (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC-криві для трьох моделей', fontsize=13, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


def plot_confusion_matrices(cms, names, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, cm, name in zip(axes, cms, names):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                    xticklabels=['Легітимний', 'Фішинг'],
                    yticklabels=['Легітимний', 'Фішинг'],
                    annot_kws={'size': 13})
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.set_xlabel('Прогноз', fontsize=11)
        ax.set_ylabel('Істинний клас', fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


def plot_feature_importance(rf_model, xgb_model, feature_names, save_path):
    rf_imp = pd.Series(rf_model.feature_importances_, index=feature_names)
    xgb_imp = pd.Series(xgb_model.feature_importances_, index=feature_names)
    rf_imp = rf_imp.sort_values(ascending=False).head(15)
    xgb_imp = xgb_imp.sort_values(ascending=False).head(15)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    sns.barplot(x=rf_imp.values, y=rf_imp.index, ax=axes[0],
                color='#2E86AB')
    axes[0].set_title('Random Forest — Топ-15 ознак', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Importance', fontsize=11)

    sns.barplot(x=xgb_imp.values, y=xgb_imp.index, ax=axes[1],
                color='#E63946')
    axes[1].set_title('XGBoost — Топ-15 ознак', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Importance', fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    return rf_imp, xgb_imp


def plot_metrics_comparison(comparison_df, save_path):
    metrics_cols = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC-AUC']
    df_plot = comparison_df.set_index('Model')[metrics_cols]
    ax = df_plot.plot(kind='bar', figsize=(11, 6), width=0.82,
                      colormap='viridis', edgecolor='white', linewidth=1.2)
    ax.set_ylim(0.85, 1.005)
    ax.set_title('Порівняння моделей за метриками класифікації',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('Значення метрики', fontsize=11)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=11)
    ax.legend(loc='lower right', fontsize=10)
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


# -------------------- Main --------------------
def main():
    X_train, X_test, y_train, y_test, feat_names = load_data()

    # 1. Random Forest
    rf_model, rf_params, rf_time = train_random_forest(X_train, y_train)
    rf_metrics, rf_cm, rf_proba = evaluate_model(
        rf_model, X_test, y_test, model_name='Random Forest')
    joblib.dump(rf_model, MODELS_DIR / 'random_forest.joblib')

    # 2. XGBoost
    xgb_model, xgb_params, xgb_time = train_xgboost(X_train, y_train)
    xgb_metrics, xgb_cm, xgb_proba = evaluate_model(
        xgb_model, X_test, y_test, model_name='XGBoost')
    joblib.dump(xgb_model, MODELS_DIR / 'xgboost.joblib')

    # 3. MLP
    mlp_model, mlp_scaler, mlp_params, mlp_time = train_mlp(X_train, y_train)
    mlp_metrics, mlp_cm, mlp_proba = evaluate_model(
        mlp_model, X_test, y_test,
        scaler=mlp_scaler, model_name='MLP', is_keras=True)
    mlp_model.save(MODELS_DIR / 'mlp_keras.keras')
    joblib.dump(mlp_scaler, MODELS_DIR / 'mlp_scaler.joblib')

    # -------------------- Підсумкова таблиця --------------------
    print('=' * 70)
    print('5. ПОРІВНЯННЯ МОДЕЛЕЙ — ПІДСУМКОВА ТАБЛИЦЯ')
    print('=' * 70)

    comparison = pd.DataFrame([
        {'Model': 'Random Forest',
         'Accuracy':  rf_metrics['accuracy'],
         'Precision': rf_metrics['precision'],
         'Recall':    rf_metrics['recall'],
         'F1-score':  rf_metrics['f1_score'],
         'ROC-AUC':   rf_metrics['roc_auc'],
         'Train_time_sec': round(rf_time, 1)},
        {'Model': 'XGBoost',
         'Accuracy':  xgb_metrics['accuracy'],
         'Precision': xgb_metrics['precision'],
         'Recall':    xgb_metrics['recall'],
         'F1-score':  xgb_metrics['f1_score'],
         'ROC-AUC':   xgb_metrics['roc_auc'],
         'Train_time_sec': round(xgb_time, 1)},
        {'Model': 'MLP (Keras)',
         'Accuracy':  mlp_metrics['accuracy'],
         'Precision': mlp_metrics['precision'],
         'Recall':    mlp_metrics['recall'],
         'F1-score':  mlp_metrics['f1_score'],
         'ROC-AUC':   mlp_metrics['roc_auc'],
         'Train_time_sec': round(mlp_time, 1)},
    ])

    print()
    print(comparison.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print()

    best_idx = comparison['F1-score'].idxmax()
    best_model = comparison.iloc[best_idx]['Model']
    print(f'Найкраща модель за F1-score: {best_model} '
          f'(F1 = {comparison.iloc[best_idx]["F1-score"]:.4f})')
    print()

    # -------------------- Збереження результатів --------------------
    comparison.to_csv(RESULTS_DIR / 'comparison_table.csv', index=False)

    full_results = {
        'random_forest': {
            'best_params': rf_params,
            'metrics': rf_metrics,
            'train_time_sec': rf_time,
            'confusion_matrix': rf_cm.tolist(),
        },
        'xgboost': {
            'best_params': xgb_params,
            'metrics': xgb_metrics,
            'train_time_sec': xgb_time,
            'confusion_matrix': xgb_cm.tolist(),
        },
        'mlp_keras': {
            'best_params': mlp_params,
            'metrics': mlp_metrics,
            'train_time_sec': mlp_time,
            'confusion_matrix': mlp_cm.tolist(),
        },
        'best_model_by_f1': best_model,
    }
    with open(RESULTS_DIR / 'metrics.json', 'w', encoding='utf-8') as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)

    # -------------------- Візуалізації --------------------
    print('Генерація графіків...')

    plot_roc_curves(
        roc_data=[
            ('Random Forest', y_test, rf_proba),
            ('XGBoost',       y_test, xgb_proba),
            ('MLP (Keras)',   y_test, mlp_proba),
        ],
        save_path=PLOTS_DIR / 'roc_curves.png',
    )
    plot_confusion_matrices(
        cms=[rf_cm, xgb_cm, mlp_cm],
        names=['Random Forest', 'XGBoost', 'MLP (Keras)'],
        save_path=PLOTS_DIR / 'confusion_matrices.png',
    )
    rf_imp, xgb_imp = plot_feature_importance(
        rf_model, xgb_model, feat_names,
        save_path=PLOTS_DIR / 'feature_importance.png',
    )
    plot_metrics_comparison(
        comparison_df=comparison,
        save_path=PLOTS_DIR / 'metrics_comparison.png',
    )

    # Збереження важливості ознак
    feat_imp_df = pd.DataFrame({
        'Feature': feat_names,
        'RF_importance': rf_model.feature_importances_,
        'XGB_importance': xgb_model.feature_importances_,
    }).sort_values('RF_importance', ascending=False)
    feat_imp_df.to_csv(RESULTS_DIR / 'feature_importance.csv', index=False)

    print()
    print('=' * 70)
    print('ГОТОВО')
    print('=' * 70)
    print(f'Моделі  -> {MODELS_DIR.resolve()}')
    print(f'Метрики -> {RESULTS_DIR.resolve()}/metrics.json')
    print(f'Таблиця -> {RESULTS_DIR.resolve()}/comparison_table.csv')
    print(f'Графіки -> {PLOTS_DIR.resolve()}/')


if __name__ == '__main__':
    main()
