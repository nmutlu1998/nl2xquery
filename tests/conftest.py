import pytest

from nl2xq.data.schema import Entity, Field, Schema

MOVIES = [
    {"_id": 1, "title": "Alpha Story", "year": 1999, "genres": ["Drama", "Crime"], "rating": 8.1,
     "director": "Ann Lee", "awards": {"wins": 3}, "cast": [{"name": "Tom", "role": "lead"}, {"name": "Eve", "role": "support"}]},
    {"_id": 2, "title": "Beta Night", "year": 2005, "genres": ["Comedy"], "rating": 6.5,
     "director": "Bo Kim", "awards": {"wins": 0}, "cast": [{"name": "Eve", "role": "lead"}]},
    {"_id": 3, "title": "Gamma Ray", "year": 2010, "genres": ["Drama"], "rating": 7.2,
     "director": "Ann Lee", "awards": {"wins": 5}, "cast": [{"name": "Tom", "role": "support"}]},
    {"_id": 4, "title": "Delta Force", "year": 2015, "genres": ["Action", "Drama"], "rating": 5.9,
     "director": "Cy Ode", "awards": {"wins": 1}, "cast": [{"name": "Max", "role": "lead"}]},
] + [
    {"_id": 10 + i, "title": f"Filler {i}", "year": 1980 + i, "genres": ["Documentary"], "rating": 5.0 + i / 10,
     "director": "Dee Fox", "awards": {"wins": 0}, "cast": [{"name": f"P{i}", "role": "lead"}]}
    for i in range(12)
]


@pytest.fixture
def movie_data():
    return {"cine": {"movies": [dict(d) for d in MOVIES]}}


@pytest.fixture
def es_schema():
    s = Schema("cine")
    e = Entity("movies")
    e.add(Field("title", "string", text=True, keyword_subfield="keyword"))
    e.add(Field("year", "number"))
    e.add(Field("rating", "number"))
    e.add(Field("genres", "string", array=True, keyword=True))
    e.add(Field("director", "string", keyword=True))
    e.add(Field("awards.wins", "number"))
    e.add(Field("cast.name", "string", array=True, keyword=True, es_nested="cast"))
    e.add(Field("cast.role", "string", array=True, keyword=True, es_nested="cast"))
    s.entities["movies"] = e
    return s


@pytest.fixture
def graph_schema():
    from nl2xq.data.schema import from_neo4j_text
    return from_neo4j_text("movies", """Node properties:
- **Movie**
  - `title`: STRING
  - `released`: INTEGER
  - `genres`: LIST
- **Person**
  - `name`: STRING
  - `born`: INTEGER
- **Genre**
  - `name`: STRING
The relationships:
(:Person)-[:ACTED_IN]->(:Movie)
(:Movie)-[:IN_GENRE]->(:Genre)""")
