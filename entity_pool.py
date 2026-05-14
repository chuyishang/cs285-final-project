# entity_pool.py
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple



def _normalize_space(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _dedupe_casefold(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in items:
        x = _normalize_space(x)
        if not x:
            continue
        k = x.casefold()
        if k in seen:
            continue
        seen.add(k)
        out.append(x)
    return out


def _block_list(block: str) -> List[str]:
    lines: List[str] = []
    for line in (block or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(_normalize_space(line))
    return _dedupe_casefold(lines)


# -----------------------------
# Big, manual fallback pools
# These are intentionally embedded in this script.
# -----------------------------
TRAVEL_CITIES_FALLBACK = _block_list(
    """
Tokyo
Yokohama
Osaka
Nagoya
Sapporo
Fukuoka
Kobe
Kyoto
Kawasaki
Saitama
Hiroshima
Sendai
Chiba
Kitakyushu
Sakai
Niigata
Hamamatsu
Shizuoka
Okayama
Kumamoto
Kagoshima
Naha
Kanazawa
Nagasaki
Hakodate
Aomori
Akita
Morioka
Yamagata
Fukushima
Mito
Utsunomiya
Maebashi
Takasaki
Koshigaya
Kawagoe
Funabashi
Matsudo
Ichikawa
Kashiwa
Yachiyo
Machida
Hachioji
Tachikawa
Yokosuka
Fujisawa
Chigasaki
Odawara
Atami
Numazu
Fuji
Toyohashi
Gifu
Tsu
Yokkaichi
Otsu
Nara
Wakayama
Himeji
Amagasaki
Nishinomiya
Uji
Iwakuni
Takamatsu
Tokushima
Matsuyama
Kochi
Oita
Miyazaki
Beppu
Sasebo
Saga

Seoul
Busan
Incheon
Daegu
Daejeon
Gwangju
Jeju
Taipei
Kaohsiung
Taichung
Tainan
Hong Kong
Macau
Shanghai
Beijing
Shenzhen
Guangzhou
Chengdu
Chongqing
Hangzhou
Nanjing
Wuhan
Xi'an
Suzhou
Tianjin
Qingdao
Harbin
Kunming
Shenyang
Dalian
Xiamen
Fuzhou
Changsha
Zhengzhou
Jinan
Ningbo
Wuxi
Hefei
Shijiazhuang
Urumqi
Lhasa
Hanoi
Ho Chi Minh City
Da Nang
Hue
Bangkok
Chiang Mai
Phuket
Singapore
Kuala Lumpur
Penang
Jakarta
Bali
Surabaya
Manila
Cebu
Davao
Phnom Penh
Siem Reap
Vientiane
Yangon
Kathmandu
Colombo
Male
New Delhi
Mumbai
Bengaluru
Hyderabad
Chennai
Kolkata
Pune
Ahmedabad
Jaipur
Agra
Goa
Lahore
Karachi
Islamabad
Dubai
Abu Dhabi
Doha
Riyadh
Jeddah
Muscat
Kuwait City
Tel Aviv
Jerusalem
Amman
Beirut
Istanbul
Ankara
Izmir
Antalya
Athens
Santorini
Mykonos
Thessaloniki
Sofia
Bucharest
Budapest
Prague
Vienna
Bratislava
Warsaw
Krakow
Gdansk
Berlin
Hamburg
Munich
Frankfurt
Cologne
Stuttgart
Dusseldorf
Amsterdam
Rotterdam
The Hague
Brussels
Antwerp
Luxembourg
Paris
Lyon
Marseille
Nice
Bordeaux
Toulouse
Montpellier
London
Manchester
Birmingham
Liverpool
Edinburgh
Glasgow
Dublin
Belfast
Madrid
Barcelona
Valencia
Seville
Granada
Lisbon
Porto
Rome
Milan
Florence
Venice
Naples
Turin
Bologna
Zurich
Geneva
Basel
Stockholm
Gothenburg
Oslo
Bergen
Copenhagen
Helsinki
Reykjavik
Moscow
Saint Petersburg
Kyiv
Tbilisi
Yerevan
Cairo
Alexandria
Marrakesh
Casablanca
Tunis
Algiers
Cape Town
Johannesburg
Durban
Nairobi
Mombasa
Addis Ababa
Dar es Salaam
Zanzibar City
Lagos
Accra
Dakar

New York
Los Angeles
Chicago
Houston
Phoenix
Philadelphia
San Antonio
San Diego
Dallas
San Jose
San Francisco
Seattle
Boston
Washington, DC
Miami
Orlando
Tampa
Atlanta
Denver
Las Vegas
Portland
Austin
Nashville
New Orleans
Minneapolis
Detroit
Cleveland
Pittsburgh
Charlotte
Raleigh
Baltimore
Salt Lake City
Honolulu
Anchorage
Vancouver
Victoria
Calgary
Edmonton
Winnipeg
Toronto
Ottawa
Montreal
Quebec City
Halifax
Mexico City
Guadalajara
Monterrey
Cancun
Havana
San Juan
Santo Domingo
San Jose (Costa Rica)
Panama City
Bogota
Medellin
Cartagena
Quito
Lima
Cusco
La Paz
Santiago
Valparaiso
Buenos Aires
Cordoba
Montevideo
Rio de Janeiro
Sao Paulo
Brasilia
Salvador
Recife
Fortaleza
Porto Alegre

Sydney
Melbourne
Brisbane
Perth
Adelaide
Canberra
Gold Coast
Auckland
Wellington
Christchurch
Queenstown
Suva
"""
)

SERVICE_CITIES_FALLBACK = _block_list(
    """
New York
Los Angeles
Chicago
Houston
Phoenix
Philadelphia
San Antonio
San Diego
Dallas
San Jose
San Francisco
Seattle
Boston
Washington, DC
Miami
Orlando
Tampa
Atlanta
Denver
Las Vegas
Portland
Austin
Nashville
New Orleans
Minneapolis
Detroit
Cleveland
Pittsburgh
Charlotte
Raleigh
Baltimore
Salt Lake City
Honolulu
Sacramento
San Bernardino
Riverside
Oakland
Fresno
Tucson
Mesa
Colorado Springs
Omaha
Kansas City
St. Louis
Cincinnati
Indianapolis
Columbus
Milwaukee
Madison
Providence
Hartford
New Haven
Richmond
Norfolk
Virginia Beach
Jacksonville
Fort Lauderdale
West Palm Beach
Charlotte
Greensboro
Durham
Chapel Hill
Boulder
Fort Collins
Albuquerque
El Paso
Santa Fe
Tulsa
Oklahoma City
Baton Rouge
Memphis
Louisville
Lexington
Buffalo
Rochester
Albany
Syracuse
Trenton
Newark
Jersey City
Hoboken
Arlington
Alexandria
Bethesda
Silver Spring
"""
)

EVENT_CATEGORIES_FALLBACK = _block_list(
    """
Music
Comedy
Tech
Food & Drink
Art
Business
Theatre
Film
Family
Sports
Fitness
Wellness
Networking
Workshops
Talks
Conferences
Meetups
Festivals
Markets
Nightlife
Outdoors
Gaming
Esports
Education
Charity
Community
Startup
Hackathon
Exhibition
Dance
Classical
Jazz
Hip-Hop
Rock
Indie
Electronic
K-Pop
Pop
Open Mic
Poetry
Book Reading
Museum
Gallery
Crafts
Photography
Design
Fashion
Science
AI
Developer
Product
Marketing
Finance
Real Estate
Travel
Language Exchange
Cultural
"""
)

CUISINES_FALLBACK = _block_list(
    """
Japanese
Sushi
Ramen
Izakaya
Yakitori
Kaiseki
Okonomiyaki
Korean
BBQ (Korean)
Bibimbap
Chinese
Cantonese
Sichuan
Hunan
Shanghainese
Taiwanese
Dim Sum
Hot Pot
Vietnamese
Pho
Banh Mi
Thai
Indian
South Indian
North Indian
Sri Lankan
Nepalese
Pakistani
Bangladeshi
Indonesian
Malaysian
Singaporean
Filipino
Middle Eastern
Lebanese
Turkish
Persian
Israeli
Greek
Mediterranean
Italian
Pizza
Pasta
Tuscan
French
Bistro
Spanish
Tapas
Basque
Portuguese
German
Austrian
Swiss
Polish
Hungarian
Czech
Nordic
Swedish
Norwegian
Danish
Finnish
British
Irish
American
Southern (US)
BBQ (American)
Cajun
Creole
Mexican
Tex-Mex
Tacos
Oaxacan
Peruvian
Brazilian
Argentinian
Colombian
Caribbean
Cuban
Jamaican
Haitian
Moroccan
Ethiopian
Kenyan
South African
Vegan
Vegetarian
Seafood
Steakhouse
Cafe
Bakery
Desserts
Ice Cream
Bubble Tea
"""
)

ENTERTAINMENT_FALLBACK = _block_list(
    """
Inception
The Matrix
Interstellar
The Dark Knight
Fight Club
Pulp Fiction
The Godfather
The Shawshank Redemption
Forrest Gump
The Lord of the Rings
The Hobbit
Harry Potter
Dune
Blade Runner
Blade Runner 2049
Arrival
Ex Machina
Parasite
Spirited Away
My Neighbor Totoro
Princess Mononoke
Howl's Moving Castle
Your Name
Weathering with You
Akira
Ghost in the Shell
Seven Samurai
Rashomon
The Grand Budapest Hotel
Whiplash
La La Land
Oppenheimer
Barbie
Everything Everywhere All at Once
Black Panther
Avengers: Endgame
Iron Man
Spider-Man: Into the Spider-Verse
Toy Story
Finding Nemo
Up
Wall-E
Coco
Inside Out
The Lion King
Frozen
Moana
Shrek

Breaking Bad
Better Call Saul
Stranger Things
Game of Thrones
House of the Dragon
The Wire
The Sopranos
Mad Men
Succession
The Crown
The Office
Parks and Recreation
Friends
Seinfeld
The Simpsons
Rick and Morty
Attack on Titan
Demon Slayer
Jujutsu Kaisen
One Piece
Naruto
Bleach
Fullmetal Alchemist
Death Note
Cowboy Bebop
Neon Genesis Evangelion

Pride and Prejudice
Jane Eyre
Wuthering Heights
1984
Animal Farm
Brave New World
Fahrenheit 451
The Catcher in the Rye
To Kill a Mockingbird
The Great Gatsby
Moby-Dick
The Odyssey
The Iliad
The Divine Comedy
The Alchemist
The Kite Runner
The Book Thief
The Hunger Games
The Handmaid's Tale
The Name of the Wind
Mistborn
The Way of Kings
The Wheel of Time
A Song of Ice and Fire
The Chronicles of Narnia
The Little Prince
The Girl with the Dragon Tattoo
Gone Girl
The Da Vinci Code
Sherlock Holmes
The Hound of the Baskervilles
Dracula
Frankenstein
The Time Machine
The War of the Worlds

The Legend of Zelda
Breath of the Wild
Tears of the Kingdom
Super Mario Odyssey
Minecraft
Fortnite
Apex Legends
League of Legends
Dota 2
Valorant
Counter-Strike
Overwatch
Stardew Valley
Animal Crossing
Elden Ring
Dark Souls
Bloodborne
Sekiro
Hades
Hollow Knight
Celeste
Undertale
Cyberpunk 2077
The Witcher 3
Red Dead Redemption 2
Grand Theft Auto V
Final Fantasy
Persona 5
Pokémon
"""
)

INFO_PROJECTS_FALLBACK = _block_list(
    """
requests
urllib3
httpx
aiohttp
fastapi
flask
django
starlette
uvicorn
gunicorn
pydantic
sqlalchemy
alembic
celery
redis
rq
pillow
opencv-python
numpy
scipy
pandas
polars
pyarrow
matplotlib
plotly
bokeh
altair
seaborn
scikit-learn
xgboost
lightgbm
catboost
statsmodels
sympy
networkx
spacy
nltk
gensim
transformers
tokenizers
datasets
evaluate
accelerate
torch
torchvision
torchaudio
jax
flax
tensorflow
keras
onnx
onnxruntime
sentence-transformers
faiss-cpu
openai
tiktoken
langchain
llama-index
chromadb
pinecone-client
weaviate-client
qdrant-client

pytest
hypothesis
tox
black
ruff
flake8
isort
mypy
pylint
coverage
sphinx
mkdocs
jupyter
ipykernel
notebook
jupyterlab
papermill
nbconvert
rich
typer
click
loguru
structlog
tenacity

boto3
botocore
google-cloud-storage
google-cloud-bigquery
azure-storage-blob
paramiko
fabric
psycopg2
asyncpg
pymongo
elasticsearch
kafka-python
confluent-kafka
pika
grpcio
protobuf
pyyaml
toml
orjson
ujson
msgpack
python-dateutil
pytz
pendulum

beautifulsoup4
lxml
scrapy
selenium
playwright
regex
python-dotenv
joblib
tqdm
"""
)

# Shopping keywords: manual building blocks + expansion (still fully inside this script).
SHOPPING_MODIFIERS = _block_list(
    """
wireless
bluetooth
usb-c
portable
compact
foldable
ergonomic
rechargeable
solar
magnetic
smart
rgb
gaming
silent
travel
budget
premium
waterproof
rugged
lightweight
mini
"""
)

SHOPPING_PRODUCTS = _block_list(
    """
wireless mouse
trackball mouse
vertical mouse
mechanical keyboard
tenkeyless keyboard
65% keyboard
numpad
keycap set
keyboard wrist rest
laptop stand
monitor arm
4k monitor
ultrawide monitor
portable monitor
webcam
ring light
microphone
usb microphone
headphones
noise cancelling headphones
wireless earbuds
gaming headset
speaker
bluetooth speaker
soundbar
portable charger
power bank
gan charger
usb-c charger
wireless charger
charging station
usb-c hub
thunderbolt dock
ethernet adapter
sd card reader
external ssd
nvme ssd enclosure
external hard drive
usb flash drive
router
mesh wifi
ethernet cable
hdmi cable
displayport cable
cable organizer
surge protector
smart plug
smart bulb
smart light strip
smart thermostat
robot vacuum
air purifier
humidifier
dehumidifier
electric kettle
coffee grinder
espresso machine
french press
coffee maker
milk frother
air fryer
toaster oven
rice cooker
slow cooker
blender
immersion blender
food scale
water bottle
insulated tumbler
lunch box
backpack
laptop backpack
messenger bag
sling bag
wallet
phone case
screen protector
tablet case
stylus
drawing tablet
e-reader
kindle cover
gaming laptop
ultrabook
laptop sleeve
pc case
cpu cooler
case fan
thermal paste
graphics card stand
gaming controller
controller charger
vr headset
fitness tracker
smartwatch band
yoga mat
resistance bands
dumbbells
jump rope
massage gun
standing desk
desk mat
office chair
footrest
desk lamp
alarm clock
white noise machine
sleep mask
earplugs
travel pillow
packing cubes
carry-on suitcase
travel adapter
camping lantern
flashlight
headlamp
multitool
first aid kit
bike lock
helmet
dash cam
car phone mount
tire inflator
seat cover
pet water fountain
cat litter box
dog leash
grooming brush
plant grow light
watering can
tool set
screwdriver set
drill
measuring tape
level tool
label maker
printer
photo printer
scanner
paper shredder
"""
)

SHOPPING_SUFFIXES = _block_list(
    """
for mac
for windows
for gaming
for travel
for small desk
for home office
with fast charging
with usb-c
with noise cancellation
with microphone
with led light
with carrying case
"""
)


def _build_shopping_fallback(limit: int = 1200) -> List[str]:
    out: List[str] = []

    # Base products (already keyword-like)
    out.extend(SHOPPING_PRODUCTS)

    # Modifier + product
    for m in SHOPPING_MODIFIERS:
        for p in SHOPPING_PRODUCTS:
            out.append(f"{m} {p}")

    # Product + suffix
    for p in SHOPPING_PRODUCTS:
        for s in SHOPPING_SUFFIXES:
            out.append(f"{p} {s}")

    # Modifier + product + suffix (keep smaller to avoid exploding size)
    small_suffixes = SHOPPING_SUFFIXES[:6]
    for m in SHOPPING_MODIFIERS[:12]:
        for p in SHOPPING_PRODUCTS[:80]:
            for s in small_suffixes:
                out.append(f"{m} {p} {s}")

    out = _dedupe_casefold(out)
    return out[:limit]


SHOPPING_KEYWORDS_FALLBACK = _build_shopping_fallback(limit=1200)


@dataclass(frozen=True)
class Entity:
    type: str   # e.g. "city", "product_keyword", "cuisine", "title_keyword", "project_name"
    value: str  # literal that MUST appear in instruction


class EntityPool:
    """
    Loads entity pools from JSON files under ./entity_pools by default.
    Falls back to built in lists if files are missing.
    """

    def __init__(self, root_dir: Optional[str] = None, seed: int = 0):
        self.rng = random.Random(seed)
        base = Path(root_dir) if root_dir else (Path(__file__).resolve().parent / "entity_pools")
        self.base_dir = base

        self.travel_cities = self._load_list("travel_cities.json", "cities", fallback=TRAVEL_CITIES_FALLBACK)

        self.shopping_keywords = self._load_list("shopping_keywords.json", "keywords", fallback=SHOPPING_KEYWORDS_FALLBACK)

        self.service_cities = self._load_list("service_cities.json", "cities", fallback=SERVICE_CITIES_FALLBACK)

        self.event_categories = self._load_list("service_event_categories.json", "categories", fallback=EVENT_CATEGORIES_FALLBACK)

        self.cuisines = self._load_list("service_cuisines.json", "cuisines", fallback=CUISINES_FALLBACK)

        self.entertainment_keywords = self._load_list("entertainment_keywords.json", "keywords", fallback=ENTERTAINMENT_FALLBACK)

        self.info_projects = self._load_list("information_projects.json", "projects", fallback=INFO_PROJECTS_FALLBACK)

        # Optional: neighborhood/landmark pools
        self.travel_landmarks = self._load_list("travel_landmarks.json", "landmarks", fallback=[
            "Shinjuku", "Gion", "Times Square", "Eiffel Tower", "Sagrada Família",
            "Marina Bay", "Namsan Tower", "Shibuya Crossing", "Arashiyama", "Ginza",
        ])

    def _load_list(self, filename: str, key: str, fallback: List[str]) -> List[str]:
        p = self.base_dir / filename
        if not p.exists():
            return fallback
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            arr = obj.get(key, [])
            if isinstance(arr, list):
                arr2 = [str(x).strip() for x in arr if str(x).strip()]
                arr2 = _dedupe_casefold(arr2)
                return arr2 if arr2 else fallback
        except Exception:
            pass
        return fallback

    def sample_for_category(self, category: str) -> Entity:
        c = (category or "").upper().strip()

        if c == "TRAVEL":
            city = self.rng.choice(self.travel_cities)
            return Entity(type="city", value=city)

        if c == "SHOPPING":
            kw = self.rng.choice(self.shopping_keywords)
            return Entity(type="product_keyword", value=kw)

        if c == "SERVICE":
            city = self.rng.choice(self.service_cities)
            return Entity(type="city", value=city)

        if c == "ENTERTAINMENT":
            kw = self.rng.choice(self.entertainment_keywords)
            return Entity(type="title_keyword", value=kw)

        if c == "INFORMATION":
            proj = self.rng.choice(self.info_projects)
            return Entity(type="project_name", value=proj)

        return Entity(type="keyword", value=self.rng.choice(self.shopping_keywords))

    def sample_service_secondary(self) -> Tuple[str, str]:
        """
        Optional helper for SERVICE tasks.
        Returns ("event_category", "Music") or ("cuisine", "Italian").
        """
        if self.rng.random() < 0.5:
            return ("event_category", self.rng.choice(self.event_categories))
        return ("cuisine", self.rng.choice(self.cuisines))

    @staticmethod
    def normalize_literal(s: str) -> str:
        return _normalize_space(s)
