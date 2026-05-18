"""
Демонстрація використання навченої моделі на нових URL.

Витягує спрощений набір ознак з URL та робить прогноз.

ВАЖЛИВО: повний набір з 30 ознак вимагає WHOIS, DNS-запитів, рендерингу
сторінки та зовнішніх сервісів (Alexa, Google Index). У цьому
демо-скрипті 9 ознак витягуються з URL, решта 21 заповнюються
нейтральним значенням 0. Через це демо схильне завищувати ризик
для незнайомих URL — для повноцінного використання потрібен
повний pipeline витягування ознак.

Використання:
    python predict.py "https://www.example.com"
    python predict.py "http://192.168.1.1/login.php?user=admin"
"""

import os
import sys
import warnings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

from pathlib import Path

import joblib
import numpy as np

from feature_extraction import (FEATURE_NAMES, double_slash_redirecting,
                                having_at_symbol, having_ip_address,
                                having_sub_domain, https_token, prefix_suffix,
                                shortening_service, ssl_final_state,
                                url_length)


MODELS_DIR = Path('../models')


def extract_url_features(url):
    """Витягує підмножину ознак, які можна обчислити лише з URL.

    Невідомі ознаки заповнюються значенням 1 (легітимне) — це консервативна
    стратегія: не додавати фейковий ризик за відсутності даних. У реальному
    розгортанні всі 30 ознак мають витягуватися повним пайплайном.
    """
    features = {fname: 1 for fname in FEATURE_NAMES}  # 1 = за замовчуванням легітимно

    features['having_IP_Address']        = having_ip_address(url)
    features['URL_Length']               = url_length(url)
    features['Shortening_Service']       = shortening_service(url)
    features['having_At_Symbol']         = having_at_symbol(url)
    features['double_slash_redirecting'] = double_slash_redirecting(url)
    features['Prefix_Suffix']            = prefix_suffix(url)
    features['having_Sub_Domain']        = having_sub_domain(url)
    features['SSLfinal_State']           = ssl_final_state(url)
    features['HTTPS_token']              = https_token(url)
    # Інші ознаки потребують додаткових запитів

    return [features[fname] for fname in FEATURE_NAMES]


def predict(url, model_name='xgboost'):
    """Робить прогноз для одного URL обраною моделлю."""
    feats = np.array(extract_url_features(url)).reshape(1, -1)

    if model_name == 'random_forest':
        model = joblib.load(MODELS_DIR / 'random_forest.joblib')
        proba = model.predict_proba(feats)[0, 1]
    elif model_name == 'xgboost':
        model = joblib.load(MODELS_DIR / 'xgboost.joblib')
        proba = model.predict_proba(feats)[0, 1]
    elif model_name == 'mlp':
        from tensorflow.keras.models import load_model
        model = load_model(MODELS_DIR / 'mlp_keras.keras')
        scaler = joblib.load(MODELS_DIR / 'mlp_scaler.joblib')
        feats_s = scaler.transform(feats)
        proba = float(model.predict(feats_s, verbose=0)[0, 0])
    else:
        raise ValueError(f'Невідома модель: {model_name}')

    label = 'ФІШИНГ' if proba > 0.5 else 'ЛЕГІТИМНИЙ'
    return label, float(proba), feats[0]


def main():
    if len(sys.argv) < 2:
        print('Демонстрація витягнутих ознак з URL та прогнозу моделей.\n')
        print('УВАГА: Демо обмежене — лише 9 з 30 ознак можна обчислити')
        print('тільки з URL. Інші 21 потребують WHOIS, DNS, Alexa, рендерингу')
        print('сторінки тощо. Для повноцінного використання потрібен повний')
        print('pipeline витягування ознак.\n')
        test_urls = [
            'https://www.google.com',
            'http://192.168.1.1/login.php',
            'http://paypal-secure-login.fake.com/account@verify',
            'https://bit.ly/3xY9aB',
            'http://https-bank-login.suspicious-domain.tk/index.html',
        ]
    else:
        test_urls = sys.argv[1:]

    for url in test_urls:
        print('=' * 78)
        print(f'URL: {url}')
        print('-' * 78)
        feats = extract_url_features(url)

        # Показуємо тільки ті ознаки, які реально обчислилися (не за замовчуванням)
        url_only_features = [
            'having_IP_Address', 'URL_Length', 'Shortening_Service',
            'having_At_Symbol', 'double_slash_redirecting', 'Prefix_Suffix',
            'having_Sub_Domain', 'SSLfinal_State', 'HTTPS_token',
        ]
        print('Ознаки, обчислені з URL:')
        for fname in url_only_features:
            idx = FEATURE_NAMES.index(fname)
            val = feats[idx]
            symbol = ('🚩' if val == -1 else
                      '⚠️ ' if val == 0 else '✅')
            label = ('підозріла' if val == -1 else
                     'нейтральна' if val == 0 else 'легітимна')
            print(f'  {symbol} {fname:<28} = {val:+d}  ({label})')

        suspicious_count = sum(1 for fname in url_only_features
                               if feats[FEATURE_NAMES.index(fname)] == -1)
        print(f'\nПідозрілих ознак: {suspicious_count} з {len(url_only_features)}')

        print('\nПрогноз моделей (з застереженням про неповний набір ознак):')
        for m in ('random_forest', 'xgboost', 'mlp'):
            try:
                label, proba, _ = predict(url, m)
                print(f'  {m:<14}: {label:<11} (P_phishing = {proba:.3f})')
            except Exception as e:
                print(f'  {m}: помилка — {e}')
        print()


if __name__ == '__main__':
    main()
