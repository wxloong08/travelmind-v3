from src.graph.state import TravelBrief, POIInfo, GuideDigest, Location


def test_travel_brief_minimal():
    brief = TravelBrief(destination="杭州", days=3, nights=2)
    assert brief.destination == "杭州"
    assert brief.travel_style == "休闲"  # default


def test_poi_info():
    poi = POIInfo(
        id="1", name="西湖", category="景点",
        lat=30.24, lng=120.15, address="杭州市西湖区",
        district="西湖区", visit_duration_min=120, tags=["自然"],
    )
    assert poi.name == "西湖"


def test_location():
    loc = Location(lat=30.24, lng=120.15, address="test")
    assert loc.lat == 30.24


def test_guide_digest():
    gd = GuideDigest(
        source_url="https://example.com",
        title="杭州攻略",
        suggested_schedule=["Day 1: 西湖"],
        must_do=["看日落"],
        avoid=["国庆去"],
        food_recommendations=[],
        transport_tips=[],
    )
    assert gd.title == "杭州攻略"
