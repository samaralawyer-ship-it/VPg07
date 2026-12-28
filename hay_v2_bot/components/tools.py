"""Инструменты Haystack-агента: факт о кошках, погода, картинка собаки."""

from __future__ import annotations

import logging

import httpx

# config импортируем первым: он выставляет HAYSTACK_TELEMETRY_ENABLED до haystack
from config import settings  # noqa: F401  (до haystack: телеметрия)
from haystack.tools import tool

logger = logging.getLogger(__name__)

CAT_FACT_URL = "https://catfact.ninja/fact"
DOG_IMAGE_URL = "https://random.dog/woof.json"
GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

WMO_CODES = {
    0: "ясно",
    1: "малооблачно",
    2: "переменная облачность",
    3: "пасмурно",
    45: "туман",
    48: "туман с изморозью",
    51: "морось",
    53: "морось",
    55: "сильная морось",
    61: "небольшой дождь",
    63: "дождь",
    65: "сильный дождь",
    71: "небольшой снег",
    73: "снег",
    75: "сильный снег",
    80: "ливни",
    81: "сильные ливни",
    82: "сильные ливни",
    95: "гроза",
    96: "гроза с градом",
    99: "гроза с градом",
}

DOG_PROMPT = (
    "На фото случайная собака. Определи породу (если уверен, иначе «похоже на …») "
    "и коротко расскажи, как эта порода появилась. Ответь по-русски, 2–4 предложения. "
    "Если на фото не собака — опиши, что на нём."
)


class ToolApiError(RuntimeError):
    """Внешний API недоступен или вернул ошибку."""


# --- факт о кошках ------------------------------------------------------


def fetch_cat_fact(timeout: float = 15.0) -> str:
    response = httpx.get(CAT_FACT_URL, timeout=timeout)
    if response.status_code != 200:
        raise ToolApiError(f"catfact вернул {response.status_code}")
    fact = (response.json().get("fact") or "").strip()
    if not fact:
        raise ToolApiError("catfact вернул пустой факт")
    return fact


@tool
def get_cat_fact() -> str:
    """Получить случайный факт о кошках. Вызывай, когда просят факт о кошках или котах."""
    try:
        return f"Факт о кошках: {fetch_cat_fact()}"
    except (ToolApiError, httpx.HTTPError, ValueError) as exc:
        logger.warning("catfact недоступен: %s", exc)
        return "Сервис фактов о кошках временно недоступен, попробуйте позже."


# --- погода (новый инструмент) ------------------------------------------


def geocode_city(city: str, timeout: float = 15.0) -> dict:
    response = httpx.get(
        GEO_URL,
        params={"name": city, "count": 1, "language": "ru", "format": "json"},
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": "VPg06Assistant/1.0"},
    )
    if response.status_code != 200:
        raise ToolApiError(f"геокодер вернул {response.status_code}")
    results = response.json().get("results") or []
    if not results:
        raise ToolApiError(f"город «{city}» не найден")
    return results[0]


def fetch_current(latitude: float, longitude: float, timeout: float = 15.0) -> dict:
    response = httpx.get(
        FORECAST_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,wind_speed_10m,weather_code",
            "timezone": "auto",
        },
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": "VPg06Assistant/1.0"},
    )
    if response.status_code != 200:
        raise ToolApiError(f"Open-Meteo вернул {response.status_code}")
    data = response.json()
    if not data.get("current"):
        raise ToolApiError("в ответе нет текущей погоды")
    return data


def format_weather(name: str, data: dict) -> str:
    current = data.get("current") or {}
    parts = [name]
    temperature = current.get("temperature_2m")
    if temperature is not None:
        parts.append(f"{temperature:+.0f} °C")
    code = current.get("weather_code")
    if code is not None:
        parts.append(WMO_CODES.get(int(code), "без описания"))
    wind = current.get("wind_speed_10m")
    if wind is not None:
        parts.append(f"ветер {wind:.0f} км/ч")
    return ", ".join(parts)


@tool
def get_weather(city: str) -> str:
    """Узнать текущую погоду в городе: температура, ветер, состояние неба.

    Вызывай, когда пользователь спрашивает про погоду или когда планирует поездку.
    city: название города (можно по-русски).
    """
    try:
        place = geocode_city(city)
        data = fetch_current(place["latitude"], place["longitude"])
    except ToolApiError as exc:
        return f"Не удалось узнать погоду: {exc}"
    except httpx.HTTPError as exc:
        logger.warning("Open-Meteo недоступен: %s", exc)
        return "Сервис погоды временно недоступен, попробуйте позже."
    return format_weather(place.get("name") or city, data)


# --- картинка собаки + анализ -------------------------------------------


def describe_image(image_url: str, prompt: str, model: str | None = None, timeout: float = 90.0) -> str:
    """Описание изображения через vision-модель ProxyAPI."""
    payload = {
        "model": model or settings.vision_model,
        "temperature": 0.3,
        "max_tokens": 250,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
    }
    headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
    response = httpx.post(
        f"{settings.openai_base_url}/chat/completions",
        json=payload,
        headers=headers,
        timeout=timeout,
    )
    if response.status_code != 200:
        raise ToolApiError(f"vision вернул {response.status_code}: {response.text[:150]}")
    data = response.json()
    content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    if isinstance(content, list):  # некоторые провайдеры возвращают части
        content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    text = str(content).strip()
    if not text:
        raise ToolApiError("vision вернул пустой ответ")
    return text


def fetch_dog_image_url(timeout: float = 20.0, attempts: int = 5) -> str:
    """random.dog иногда отдаёт mp4 — пропускаем такие ответы."""
    for _ in range(attempts):
        response = httpx.get(DOG_IMAGE_URL, timeout=timeout)
        if response.status_code != 200:
            raise ToolApiError(f"random.dog вернул {response.status_code}")
        url = str(response.json().get("url") or "")
        clean = url.split("?")[0].lower()
        if clean.endswith(IMAGE_EXTENSIONS):
            return url
    raise ToolApiError("random.dog не вернул картинку")


@tool
def get_dog_photo() -> str:
    """Получить случайную фотографию собаки и описание породы.

    Вызывай, когда пользователь просит показать собаку, фото собаки или рассказать о породе.
    Возвращает маркер [IMAGE]url[/IMAGE] и текстовое описание — сохрани маркер в ответе.
    """
    try:
        url = fetch_dog_image_url()
        description = describe_image(url, DOG_PROMPT)
    except (ToolApiError, httpx.HTTPError, ValueError) as exc:
        logger.warning("картинка собаки недоступна: %s", exc)
        return "Не удалось получить фото собаки или его описание, попробуйте позже."
    return f"[IMAGE]{url}[/IMAGE]\n{description}"


TOOLS = [get_cat_fact, get_weather, get_dog_photo]