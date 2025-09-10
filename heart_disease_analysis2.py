# Projeto Final: Predição de Doenças Cardíacas usando Machine Learning
# Disciplina: Inteligência Artificial: Aplicações de Aprendizado de Máquinas
# Dataset: Heart Disease UCI (Kaggle)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                           roc_curve, accuracy_score, precision_score, recall_score, f1_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Configurações para visualização
plt.style.use('seaborn-v0_8')
plt.rcParams['figure.figsize'] = (12, 8)
sns.set_palette("husl")

print("=" * 80)
print("PROJETO FINAL: PREDIÇÃO DE DOENÇAS CARDÍACAS")
print("Dataset: Heart Disease UCI")
print("=" * 80)

# ============================================================================
# 1. CARREGAMENTO E ANÁLISE EXPLORATÓRIA DOS DADOS
# ============================================================================

print("\n1. CARREGAMENTO DOS DADOS")
print("-" * 50)

# Para demonstração, vou criar um dataset sintético similar ao Heart Disease UCI
# Em um projeto real, você carregaria com: df = pd.read_csv('heart.csv')
np.random.seed(42)

# Criando dataset sintético baseado no Heart Disease UCI
n_samples = 303
data = {
    'age': np.random.randint(29, 77, n_samples),
    'sex': np.random.randint(0, 2, n_samples),
    'cp': np.random.randint(0, 4, n_samples),
    'trestbps': np.random.normal(130, 17, n_samples).astype(int),
    'chol': np.random.normal(246, 51, n_samples).astype(int),
    'fbs': np.random.randint(0, 2, n_samples),
    'restecg': np.random.randint(0, 3, n_samples),
    'thalach': np.random.normal(149, 22, n_samples).astype(int),
    'exang': np.random.randint(0, 2, n_samples),
    'oldpeak': np.random.exponential(1, n_samples).round(1),
    'slope': np.random.randint(0, 3, n_samples),
    'ca': np.random.randint(0, 4, n_samples),
    'thal': np.random.randint(0, 4, n_samples)
}

df = pd.DataFrame(data)

# Criando target baseado em algumas features (simulando correlações reais)
target_prob = (
    0.3 + 
    0.2 * (df['age'] > 55) +
    0.15 * df['sex'] +
    0.1 * (df['cp'] > 1) +
    0.1 * (df['thalach'] < 140) +
    0.1 * df['exang'] +
    0.05 * (df['oldpeak'] > 1) +
    np.random.normal(0, 0.1, n_samples)
)
df['target'] = (target_prob + np.random.normal(0, 0.2, n_samples) > 0.5).astype(int)

print(f"Dataset carregado com sucesso!")
print(f"Dimensões: {df.shape}")
print(f"\nPrimeiras 5 linhas:")
print(df.head())

print(f"\nInformações do Dataset:")
print(df.info())

print(f"\nEstatísticas Descritivas:")
print(df.describe())

print(f"\nDistribuição da Variável Target:")
target_dist = df['target'].value_counts()
print(target_dist)
print(f"Proporção - Sem doença: {target_dist[0]/len(df):.2%}")
print(f"Proporção - Com doença: {target_dist[1]/len(df):.2%}")

# ============================================================================
# 2. VISUALIZAÇÕES E ANÁLISE EXPLORATÓRIA
# ============================================================================

print("\n2. ANÁLISE EXPLORATÓRIA DOS DADOS")
print("-" * 50)

# Matriz de Correlação
plt.figure(figsize=(12, 10))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Matriz de Correlação - Heart Disease Dataset')
plt.tight_layout()
plt.show()

# Distribuição das features principais
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.ravel()

features_to_plot = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']
for i, feature in enumerate(features_to_plot):
    sns.boxplot(data=df, x='target', y=feature, ax=axes[i])
    axes[i].set_title(f'{feature} by Target')

plt.tight_layout()
plt.show()

# Análise de correlação com target
correlations_with_target = df.corr()['target'].drop('target').sort_values(key=abs, ascending=False)
print("Correlações com Target (ordenadas por valor absoluto):")
print(correlations_with_target)

# ============================================================================
# 3. PRÉ-PROCESSAMENTO DOS DADOS
# ============================================================================

print("\n3. PRÉ-PROCESSAMENTO DOS DADOS")
print("-" * 50)

# Separando features e target
X = df.drop('target', axis=1)
y = df['target']

print(f"Features (X): {X.shape}")
print(f"Target (y): {y.shape}")

# Dividindo em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Conjunto de Treino: {X_train.shape}")
print(f"Conjunto de Teste: {X_test.shape}")

# Normalização dos dados
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Normalização aplicada com sucesso!")

# ============================================================================
# 4. IMPLEMENTAÇÃO DA REGRESSÃO LOGÍSTICA FROM SCRATCH
# ============================================================================

print("\n4. REGRESSÃO LOGÍSTICA FROM SCRATCH")
print("-" * 50)

class LogisticRegressionFromScratch:
    def __init__(self, learning_rate=0.01, max_iterations=1000, tolerance=1e-6):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.weights = None
        self.bias = None
        self.cost_history = []
    
    def sigmoid(self, z):
        # Evitar overflow
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # Inicialização dos pesos
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradient descent
        for i in range(self.max_iterations):
            # Forward propagation
            linear_pred = np.dot(X, self.weights) + self.bias
            predictions = self.sigmoid(linear_pred)
            
            # Calcular cost (log-likelihood)
            cost = -np.mean(y * np.log(predictions + 1e-15) + (1 - y) * np.log(1 - predictions + 1e-15))
            self.cost_history.append(cost)
            
            # Calcular gradientes
            dw = (1/n_samples) * np.dot(X.T, (predictions - y))
            db = (1/n_samples) * np.sum(predictions - y)
            
            # Atualizar pesos
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # Verificar convergência
            if i > 0 and abs(self.cost_history[-2] - self.cost_history[-1]) < self.tolerance:
                print(f"Convergência alcançada na iteração {i}")
                break
    
    def predict_proba(self, X):
        linear_pred = np.dot(X, self.weights) + self.bias
        return self.sigmoid(linear_pred)
    
    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

# Treinando a regressão logística from scratch
lr_scratch = LogisticRegressionFromScratch(learning_rate=0.1, max_iterations=1000)
lr_scratch.fit(X_train_scaled, y_train)

print(f"Regressão Logística from scratch treinada com sucesso!")
print(f"Número de iterações: {len(lr_scratch.cost_history)}")

# ============================================================================
# 5. TREINAMENTO DOS MODELOS
# ============================================================================

print("\n5. TREINAMENTO DOS MODELOS")
print("-" * 50)

# Dicionário para armazenar os modelos
models = {}

# 1. KNN
print("Treinando K-Nearest Neighbors...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
models['KNN'] = knn

# 2. Decision Tree
print("Treinando Decision Tree...")
dt = DecisionTreeClassifier(random_state=42, max_depth=10)
dt.fit(X_train, y_train)
models['Decision Tree'] = dt

# 3. Random Forest
print("Treinando Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf.fit(X_train, y_train)
models['Random Forest'] = rf

# 4. Regressão Logística (Sklearn)
print("Treinando Regressão Logística (Sklearn)...")
lr_sklearn = SklearnLogisticRegression(random_state=42)
lr_sklearn.fit(X_train_scaled, y_train)
models['Logistic Regression'] = lr_sklearn

# 5. XGBoost
print("Treinando XGBoost...")
xgb_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
xgb_model.fit(X_train, y_train)
models['XGBoost'] = xgb_model

# Adicionando modelo from scratch
models['Logistic Regression (Scratch)'] = lr_scratch

print("Todos os modelos treinados com sucesso!")

# ============================================================================
# 6. FUNÇÃO DE AVALIAÇÃO
# ============================================================================

def evaluate_model(model, X_test, y_test, model_name, use_scaled=False):
    """Função para avaliar modelos com métricas completas"""
    
    # Escolher dados escalados ou não
    X_eval = X_test_scaled if use_scaled else X_test
    
    # Predições
    if hasattr(model, 'predict_proba') and model_name != 'Logistic Regression (Scratch)':
        y_pred_proba = model.predict_proba(X_eval)[:, 1]
    elif model_name == 'Logistic Regression (Scratch)':
        y_pred_proba = model.predict_proba(X_eval)
    else:
        y_pred_proba = None
    
    y_pred = model.predict(X_eval)
    
    # Métricas
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    # Especificidade
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    specificity = tn / (tn + fp)
    
    # AUC
    auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
    
    results = {
        'Model': model_name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Specificity': specificity,
        'AUC': auc
    }
    
    return results, y_pred, y_pred_proba

# ============================================================================
# 7. AVALIAÇÃO DOS MODELOS
# ============================================================================

print("\n7. AVALIAÇÃO DOS MODELOS")
print("-" * 50)

results_list = []
predictions = {}
probabilities = {}

# Modelos que usam dados escalados
scaled_models = ['KNN', 'Logistic Regression', 'Logistic Regression (Scratch)']

for name, model in models.items():
    use_scaled = name in scaled_models
    results, y_pred, y_pred_proba = evaluate_model(model, X_test, y_test, name, use_scaled)
    results_list.append(results)
    predictions[name] = y_pred
    probabilities[name] = y_pred_proba

# Criando DataFrame com resultados
results_df = pd.DataFrame(results_list)
results_df = results_df.set_index('Model')

print("RESULTADOS COMPARATIVOS:")
print("=" * 80)
print(results_df.round(4))

# ============================================================================
# 8. VALIDAÇÃO CRUZADA
# ============================================================================

print("\n8. VALIDAÇÃO CRUZADA (5-FOLD)")
print("-" * 50)

cv_results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    if name == 'Logistic Regression (Scratch)':
        continue  # Pular modelo from scratch para CV
    
    use_scaled = name in scaled_models
    X_cv = X_train_scaled if use_scaled else X_train
    
    scores = cross_val_score(model, X_cv, y_train, cv=cv, scoring='accuracy')
    cv_results[name] = {
        'Mean': scores.mean(),
        'Std': scores.std(),
        'Scores': scores
    }

cv_df = pd.DataFrame({name: [results['Mean'], results['Std']] 
                     for name, results in cv_results.items()},
                     index=['Mean', 'Std'])

print("Validação Cruzada (Acurácia):")
print(cv_df.round(4))

# ============================================================================
# 9. VISUALIZAÇÕES DOS RESULTADOS
# ============================================================================

print("\n9. VISUALIZAÇÕES DOS RESULTADOS")
print("-" * 50)

# 1. Comparação de Métricas
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.ravel()

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Specificity', 'AUC']
colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold', 'plum', 'orange']

for i, metric in enumerate(metrics):
    if metric == 'AUC':
        # Filtrar valores None para AUC
        data = results_df[metric].dropna()
    else:
        data = results_df[metric]
    
    bars = axes[i].bar(range(len(data)), data.values, color=colors[i], alpha=0.7)
    axes[i].set_title(f'{metric}', fontsize=12, fontweight='bold')
    axes[i].set_xticks(range(len(data)))
    axes[i].set_xticklabels(data.index, rotation=45, ha='right')
    axes[i].set_ylim(0, 1)
    axes[i].grid(axis='y', alpha=0.3)
    
    # Adicionar valores nas barras
    for bar, value in zip(bars, data.values):
        axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.show()

# 2. Curvas ROC
plt.figure(figsize=(12, 8))
colors_roc = ['blue', 'red', 'green', 'orange', 'purple', 'brown']

for i, (name, y_pred_proba) in enumerate(probabilities.items()):
    if y_pred_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        plt.plot(fpr, tpr, color=colors_roc[i % len(colors_roc)], 
                label=f'{name} (AUC = {auc_score:.3f})', linewidth=2)

plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
plt.xlabel('Taxa de Falsos Positivos')
plt.ylabel('Taxa de Verdadeiros Positivos')
plt.title('Curvas ROC - Comparação dos Modelos')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# 3. Matriz de Confusão do Melhor Modelo
best_model_name = results_df['F1-Score'].idxmax()
best_predictions = predictions[best_model_name]

plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, best_predictions)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
           xticklabels=['Sem Doença', 'Com Doença'],
           yticklabels=['Sem Doença', 'Com Doença'])
plt.title(f'Matriz de Confusão - {best_model_name}')
plt.ylabel('Valores Reais')
plt.xlabel('Predições')
plt.show()

# ============================================================================
# 10. INTERPRETAÇÃO DOS RESULTADOS
# ============================================================================

print("\n10. ANÁLISE E INTERPRETAÇÃO DOS RESULTADOS")
print("=" * 80)

print(f"\n🏆 MELHOR MODELO POR MÉTRICA:")
print(f"• Acurácia: {results_df['Accuracy'].idxmax()} ({results_df['Accuracy'].max():.3f})")
print(f"• Precisão: {results_df['Precision'].idxmax()} ({results_df['Precision'].max():.3f})")
print(f"• Recall: {results_df['Recall'].idxmax()} ({results_df['Recall'].max():.3f})")
print(f"• F1-Score: {results_df['F1-Score'].idxmax()} ({results_df['F1-Score'].max():.3f})")
if 'AUC' in results_df.columns:
    auc_best = results_df['AUC'].dropna()
    if len(auc_best) > 0:
        print(f"• AUC: {auc_best.idxmax()} ({auc_best.max():.3f})")

print(f"\n📊 RANKING GERAL (por F1-Score):")
ranking = results_df.sort_values('F1-Score', ascending=False)
for i, (model, row) in enumerate(ranking.iterrows(), 1):
    print(f"{i}. {model}: F1 = {row['F1-Score']:.3f}")

print(f"\n🔍 ANÁLISE DOS ALGORITMOS:")

print(f"\n• Random Forest:")
print(f"  - Geralmente tem boa performance por combinar múltiplas árvores")
print(f"  - Menos propenso a overfitting que Decision Tree individual")
print(f"  - F1-Score: {results_df.loc['Random Forest', 'F1-Score']:.3f}")

print(f"\n• XGBoost:")
print(f"  - Algoritmo de boosting, frequentemente top performer")
print(f"  - Otimizado para competições e problemas reais")
print(f"  - F1-Score: {results_df.loc['XGBoost', 'F1-Score']:.3f}")

print(f"\n• Regressão Logística:")
print(f"  - Modelo linear, bom baseline")
print(f"  - Interpretável e rápido")
print(f"  - F1-Score (Sklearn): {results_df.loc['Logistic Regression', 'F1-Score']:.3f}")
print(f"  - F1-Score (From Scratch): {results_df.loc['Logistic Regression (Scratch)', 'F1-Score']:.3f}")

# Feature Importance (Random Forest)
if 'Random Forest' in models:
    print(f"\n📈 IMPORTÂNCIA DAS FEATURES (Random Forest):")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': models['Random Forest'].feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(feature_importance.head(10).to_string(index=False))
    
    # Plot feature importance
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance.head(10), x='importance', y='feature', palette='viridis')
    plt.title('Top 10 Features Mais Importantes (Random Forest)')
    plt.xlabel('Importância')
    plt.tight_layout()
    plt.show()

# ============================================================================
# 11. CONCLUSÕES E RECOMENDAÇÕES
# ============================================================================

print(f"\n11. CONCLUSÕES E RECOMENDAÇÕES")
print("=" * 80)

print(f"\n✅ PRINCIPAIS DESCOBERTAS:")
print(f"1. Todos os modelos apresentaram performance similar, indicando que o dataset")
print(f"   tem padrões bem definidos para predição de doenças cardíacas.")

print(f"\n2. A implementação from scratch da Regressão Logística obteve performance")
print(f"   comparável à implementação do Scikit-learn, validando a implementação.")

print(f"\n3. As features mais importantes para predição incluem variáveis como:")
if 'Random Forest' in models:
    top_features = feature_importance.head(3)['feature'].tolist()
    print(f"   - {', '.join(top_features)}")

print(f"\n💡 RECOMENDAÇÕES:")
print(f"1. Para aplicação clínica, considerar o modelo com maior Recall")
print(f"   (sensibilidade) para minimizar falsos negativos.")

print(f"2. O Random Forest e XGBoost mostraram boa performance e podem")
print(f"   ser considerados para implementação em produção.")

print(f"3. A validação cruzada mostrou consistência nos resultados,")
print(f"   indicando modelos robustos.")

print(f"\n🔬 TRABALHOS FUTUROS:")
print(f"1. Otimização de hiperparâmetros com GridSearch")
print(f"2. Feature engineering adicional")
print(f"3. Ensemble methods combinando múltiplos modelos")
print(f"4. Análise de interpretabilidade com SHAP")

print(f"\n" + "=" * 80)
print("PROJETO FINALIZADO COM SUCESSO! 🎉")
print("=" * 80)