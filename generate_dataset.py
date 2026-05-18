"""
Генерація синтетичного датасету фішингових веб-сайтів.

Датасет імітує структуру UCI Phishing Websites Dataset (Mohammad et al., 2014).
Кожен зразок має 30 ознак зі значеннями {-1, 0, 1} та цільову мітку:
   1 — фішинговий сайт
  -1 — легітимний сайт

Розподіли ознак для кожного класу базуються на емпіричних спостереженнях:
фішингові сайти частіше мають IP замість домену, скорочені URL, символ '@',
дефіси, відсутність HTTPS, малий вік домену тощо.
"""

import numpy as np
import pandas as pd

from feature_extraction import FEATURE_NAMES


# Ймовірності значень {-1, 0, 1} для кожної ознаки в кожному класі.
# Формат: feature_name -> (P_phishing, P_legitimate)
# де P = (p_neg1, p_zero, p_one)
FEATURE_DISTRIBUTIONS = {
    'having_IP_Address':         ((0.42, 0.0, 0.58), (0.06, 0.0, 0.94)),
    'URL_Length':                ((0.50, 0.32, 0.18), (0.15, 0.30, 0.55)),
    'Shortening_Service':        ((0.28, 0.0, 0.72), (0.07, 0.0, 0.93)),
    'having_At_Symbol':          ((0.18, 0.0, 0.82), (0.04, 0.0, 0.96)),
    'double_slash_redirecting':  ((0.22, 0.0, 0.78), (0.06, 0.0, 0.94)),
    'Prefix_Suffix':             ((0.65, 0.0, 0.35), (0.22, 0.0, 0.78)),
    'having_Sub_Domain':         ((0.38, 0.36, 0.26), (0.15, 0.30, 0.55)),
    'SSLfinal_State':            ((0.55, 0.18, 0.27), (0.12, 0.18, 0.70)),
    'Domain_registration_length':((0.60, 0.0, 0.40), (0.28, 0.0, 0.72)),
    'Favicon':                   ((0.32, 0.0, 0.68), (0.10, 0.0, 0.90)),
    'port':                      ((0.18, 0.0, 0.82), (0.05, 0.0, 0.95)),
    'HTTPS_token':               ((0.27, 0.0, 0.73), (0.07, 0.0, 0.93)),
    'Request_URL':               ((0.42, 0.32, 0.26), (0.15, 0.25, 0.60)),
    'URL_of_Anchor':             ((0.50, 0.32, 0.18), (0.13, 0.25, 0.62)),
    'Links_in_tags':             ((0.38, 0.40, 0.22), (0.15, 0.30, 0.55)),
    'SFH':                       ((0.45, 0.22, 0.33), (0.10, 0.15, 0.75)),
    'Submitting_to_email':       ((0.27, 0.0, 0.73), (0.07, 0.0, 0.93)),
    'Abnormal_URL':              ((0.50, 0.0, 0.50), (0.16, 0.0, 0.84)),
    'Redirect':                  ((0.32, 0.32, 0.36), (0.15, 0.25, 0.60)),
    'on_mouseover':              ((0.22, 0.0, 0.78), (0.07, 0.0, 0.93)),
    'RightClick':                ((0.18, 0.0, 0.82), (0.05, 0.0, 0.95)),
    'popUpWidnow':               ((0.27, 0.0, 0.73), (0.10, 0.0, 0.90)),
    'Iframe':                    ((0.22, 0.0, 0.78), (0.07, 0.0, 0.93)),
    'age_of_domain':             ((0.65, 0.0, 0.35), (0.22, 0.0, 0.78)),
    'DNSRecord':                 ((0.45, 0.0, 0.55), (0.10, 0.0, 0.90)),
    'web_traffic':               ((0.42, 0.32, 0.26), (0.15, 0.30, 0.55)),
    'Page_Rank':                 ((0.60, 0.0, 0.40), (0.22, 0.0, 0.78)),
    'Google_Index':              ((0.37, 0.0, 0.63), (0.10, 0.0, 0.90)),
    'Links_pointing_to_page':    ((0.42, 0.32, 0.26), (0.15, 0.32, 0.53)),
    'Statistical_report':        ((0.50, 0.0, 0.50), (0.10, 0.0, 0.90)),
}


def sample_feature(probs, rng):
    """Вибирає значення з {-1, 0, 1} згідно ймовірностей."""
    return rng.choice([-1, 0, 1], p=probs)


def generate_dataset(n_samples=11000, phishing_ratio=0.45, random_state=42):
    """Генерує датасет із заданим співвідношенням класів."""
    rng = np.random.default_rng(random_state)
    n_phish = int(n_samples * phishing_ratio)
    n_legit = n_samples - n_phish

    rows = []
    labels = []

    for _ in range(n_phish):
        row = []
        for fname in FEATURE_NAMES:
            phish_probs, _ = FEATURE_DISTRIBUTIONS[fname]
            row.append(sample_feature(phish_probs, rng))
        rows.append(row)
        labels.append(1)

    for _ in range(n_legit):
        row = []
        for fname in FEATURE_NAMES:
            _, legit_probs = FEATURE_DISTRIBUTIONS[fname]
            row.append(sample_feature(legit_probs, rng))
        rows.append(row)
        labels.append(-1)

    df = pd.DataFrame(rows, columns=FEATURE_NAMES)
    df['Result'] = labels

    # Перемішуємо
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return df


def main():
    print('=' * 60)
    print('Генерація датасету фішингових веб-сайтів')
    print('=' * 60)

    df = generate_dataset(n_samples=8000, phishing_ratio=0.45,
                          random_state=42)

    out_path = '../data/phishing_dataset.csv'
    df.to_csv(out_path, index=False)

    print(f'Згенеровано зразків:        {len(df)}')
    print(f'Кількість ознак:            {len(FEATURE_NAMES)}')
    print(f'Фішингових сайтів (1):      {(df["Result"] == 1).sum()}')
    print(f'Легітимних сайтів (-1):     {(df["Result"] == -1).sum()}')
    print(f'Збережено у:                {out_path}')
    print()
    print('Перші 5 рядків:')
    print(df.head())


if __name__ == '__main__':
    main()
