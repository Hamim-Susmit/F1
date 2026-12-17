from unittest.mock import patch
from src.data.weather_collector import fetch_weather

def test_weather_request():
    with patch('src.data.weather_collector.requests.get') as get:
        get.return_value.json.return_value = {'weather': []}
        assert fetch_weather('https://example.com', 'dummy', 1, 2) == {'weather': []}
        get.return_value.raise_for_status.assert_called_once()
        assert get.call_args.kwargs['timeout'] == 10
