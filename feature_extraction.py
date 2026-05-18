"""
Модуль витягування ознак з URL для виявлення фішингових веб-сайтів.

Реалізує 30 ознак на основі досліджень UCI Phishing Websites Dataset
та робіт Mohammad et al. (2014). Ознаки розділено на 4 групи:
  1. Адресні (URL-based): структура, довжина, спецсимволи
  2. Аномальні: HTTPS, редиректи, домени
  3. HTML/JavaScript: вміст сторінки
  4. Доменні: WHOIS, вік, рейтинг

Кожна ознака приймає значення {-1, 0, 1}:
  -1 — підозріла (ймовірно фішинг)
   0 — нейтральна
   1 — легітимна
"""

import re
from urllib.parse import urlparse


def having_ip_address(url):
    """Наявність IP-адреси замість доменного імені."""
    pattern = r'(?:[0-9]{1,3}\.){3}[0-9]{1,3}'
    return -1 if re.search(pattern, url) else 1


def url_length(url):
    """Довжина URL: <54 — легітимна, 54-75 — підозріла, >75 — фішинг."""
    if len(url) < 54:
        return 1
    elif len(url) <= 75:
        return 0
    return -1


def shortening_service(url):
    """Використання сервісів скорочення посилань (bit.ly, tinyurl тощо)."""
    pattern = (r'bit\.ly|goo\.gl|shorte\.st|go2l\.ink|x\.co|ow\.ly|t\.co|'
               r'tinyurl|tr\.im|is\.gd|cli\.gs|yfrog\.com|migre\.me|ff\.im|'
               r'tiny\.cc|url4\.eu|twit\.ac|su\.pr|twurl\.nl|snipurl\.com|'
               r'short\.to|BudURL\.com|ping\.fm|post\.ly|Just\.as|bkite\.com|'
               r'snipr\.com|fic\.kr|loopt\.us|doiop\.com|short\.ie|kl\.am|'
               r'wp\.me|rubyurl\.com|om\.ly|to\.ly|bit\.do|t\.co|lnkd\.in')
    return -1 if re.search(pattern, url, re.IGNORECASE) else 1


def having_at_symbol(url):
    """Наявність '@' — браузер ігнорує текст до нього."""
    return -1 if '@' in url else 1


def double_slash_redirecting(url):
    """Наявність '//' після позиції 7 (схема) — ознака редиректу."""
    last_pos = url.rfind('//')
    return -1 if last_pos > 7 else 1


def prefix_suffix(url):
    """Дефіси у домені — часто використовуються фішерами."""
    try:
        domain = urlparse(url).netloc
        return -1 if '-' in domain else 1
    except Exception:
        return -1


def having_sub_domain(url):
    """Кількість піддоменів."""
    try:
        domain = urlparse(url).netloc
        domain = domain.replace('www.', '')
        dots = domain.count('.')
        if dots == 1:
            return 1
        elif dots == 2:
            return 0
        return -1
    except Exception:
        return -1


def ssl_final_state(url):
    """Перевірка HTTPS у URL (спрощена)."""
    return 1 if url.startswith('https://') else -1


def domain_registration_length(years):
    """Термін реєстрації домену: <1 року — підозріло."""
    return -1 if years < 1 else 1


def favicon(external):
    """Чи завантажується favicon з зовнішнього домену."""
    return -1 if external else 1


def port(non_standard):
    """Використання нестандартних портів."""
    return -1 if non_standard else 1


def https_token(url):
    """Наявність 'https' у частині домену (маскування)."""
    try:
        domain = urlparse(url).netloc
        return -1 if 'https' in domain.lower() else 1
    except Exception:
        return -1


def request_url(percent_external):
    """Відсоток зовнішніх ресурсів (img, audio, video)."""
    if percent_external < 22:
        return 1
    elif percent_external < 61:
        return 0
    return -1


def url_of_anchor(percent_invalid):
    """Відсоток невалідних або зовнішніх <a> тегів."""
    if percent_invalid < 31:
        return 1
    elif percent_invalid <= 67:
        return 0
    return -1


def links_in_tags(percent):
    """Відсоток зовнішніх посилань у <Meta>, <Script>, <Link>."""
    if percent < 17:
        return 1
    elif percent <= 81:
        return 0
    return -1


def sfh(action_value):
    """Server Form Handler: куди відправляється форма.
    'about:blank' або '' — фішинг; зовнішній домен — підозра."""
    if action_value in ('', 'about:blank'):
        return -1
    elif action_value == 'external':
        return 0
    return 1


def submitting_to_email(has_mailto):
    """Форма відправляє дані на email."""
    return -1 if has_mailto else 1


def abnormal_url(matches_whois):
    """Чи збігається URL з WHOIS-записом."""
    return 1 if matches_whois else -1


def redirect_count(count):
    """Кількість редиректів."""
    if count <= 1:
        return 1
    elif count <= 4:
        return 0
    return -1


def on_mouseover(changes):
    """Зміна status bar при onMouseOver."""
    return -1 if changes else 1


def right_click_disabled(disabled):
    """Заборона правої кнопки миші."""
    return -1 if disabled else 1


def popup_window(has_popup):
    """Наявність pop-up з текстовими полями."""
    return -1 if has_popup else 1


def iframe_redirection(has_iframe):
    """Невидимі iframe."""
    return -1 if has_iframe else 1


def age_of_domain(months):
    """Вік домену: <6 місяців — підозра."""
    return -1 if months < 6 else 1


def dns_record(found):
    """Наявність DNS-запису."""
    return 1 if found else -1


def web_traffic(rank):
    """Рейтинг трафіку Alexa."""
    if rank == 0:
        return -1
    elif rank > 100000:
        return 0
    return 1


def page_rank(rank):
    """Google PageRank: <0.2 — підозра."""
    return -1 if rank < 0.2 else 1


def google_index(indexed):
    """Чи проіндексовано Google."""
    return 1 if indexed else -1


def links_pointing(count):
    """Кількість зовнішніх посилань на сторінку."""
    if count == 0:
        return -1
    elif count <= 2:
        return 0
    return 1


def statistical_report(in_top):
    """Чи є URL/IP у топ-фішингу за PhishTank/StopBadware."""
    return -1 if in_top else 1


# Порядок ознак у фінальному датасеті
FEATURE_NAMES = [
    'having_IP_Address',
    'URL_Length',
    'Shortening_Service',
    'having_At_Symbol',
    'double_slash_redirecting',
    'Prefix_Suffix',
    'having_Sub_Domain',
    'SSLfinal_State',
    'Domain_registration_length',
    'Favicon',
    'port',
    'HTTPS_token',
    'Request_URL',
    'URL_of_Anchor',
    'Links_in_tags',
    'SFH',
    'Submitting_to_email',
    'Abnormal_URL',
    'Redirect',
    'on_mouseover',
    'RightClick',
    'popUpWidnow',
    'Iframe',
    'age_of_domain',
    'DNSRecord',
    'web_traffic',
    'Page_Rank',
    'Google_Index',
    'Links_pointing_to_page',
    'Statistical_report',
]
