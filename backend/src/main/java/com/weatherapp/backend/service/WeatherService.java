package com.weatherapp.backend.service;

import com.weatherapp.backend.model.WeatherQuery;
import com.weatherapp.backend.repository.WeatherQueryRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.stereotype.Service;
import org.springframework.web.client.HttpClientErrorException;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.util.UriComponentsBuilder;

import java.net.URI;
import java.time.Instant;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Pattern;

@Service
@SuppressWarnings("unchecked")
public class WeatherService {

    private static final Logger log = LoggerFactory.getLogger(WeatherService.class);

    private static final Set<String> ALLOWED_TYPES = Set.of(
            "temperature", "humidity", "precipitation", "wind_radiation");

    private static final long FORECAST_CACHE_TTL_SECONDS = 900; // 15 minutes
    private static final int FORECAST_CACHE_MAX_ENTRIES = 256;

    private record CachedForecast(Map<String, Object> data, Instant cachedAt) {
        boolean isFresh() {
            return Instant.now().isBefore(cachedAt.plusSeconds(FORECAST_CACHE_TTL_SECONDS));
        }
    }

    private final WeatherQueryRepository repository;
    private final RestTemplate restTemplate;
    // Separate RestTemplate for AI service with a long read timeout
    // (CPU LLM inference can take 2-4 minutes).
    private final RestTemplate aiRestTemplate;
    private final ConcurrentHashMap<String, CachedForecast> forecastCache = new ConcurrentHashMap<>();

    @Value("${ml.service.url:http://localhost:8000}")
    private String mlServiceUrl;

    @Value("${openweather.api.key:}")
    private String openWeatherApiKey;

    @Value("${ai.service.url:http://localhost:8010}")
    private String aiServiceUrl;

    public WeatherService(WeatherQueryRepository repository) {
        this.repository = repository;

        SimpleClientHttpRequestFactory defaultFactory = new SimpleClientHttpRequestFactory();
        defaultFactory.setConnectTimeout(10_000);
        defaultFactory.setReadTimeout(60_000);
        this.restTemplate = new RestTemplate(defaultFactory);

        SimpleClientHttpRequestFactory aiFactory = new SimpleClientHttpRequestFactory();
        aiFactory.setConnectTimeout(10_000);
        aiFactory.setReadTimeout(360_000);
        this.aiRestTemplate = new RestTemplate(aiFactory);
    }

    /**
     * Build a URI whose query values are expanded as URI variables and encoded strictly, so user-supplied
     * text (city names containing '&', '+', '#', spaces, non-ASCII, ...) can never alter the query structure.
     */
    private static URI buildQueryUri(String baseUrl, Map<String, Object> params) {
        UriComponentsBuilder builder = UriComponentsBuilder.fromHttpUrl(baseUrl);
        for (String name : params.keySet()) {
            builder.queryParam(name, "{" + name + "}");
        }
        return builder.encode().buildAndExpand(params).toUri();
    }

    private static Map<String, Object> params(Object... keyValues) {
        Map<String, Object> map = new LinkedHashMap<>();
        for (int i = 0; i + 1 < keyValues.length; i += 2) {
            map.put(String.valueOf(keyValues[i]), keyValues[i + 1]);
        }
        return map;
    }

    private boolean hasOpenWeatherApiKey() {
        return openWeatherApiKey != null
                && !openWeatherApiKey.isBlank()
                && !"YOUR_OPENWEATHER_API_KEY".equals(openWeatherApiKey.trim());
    }

    public String normalizeAndValidateType(String type) {
        if (type == null || type.isBlank()) {
            return "temperature";
        }
        String normalized = type.toLowerCase(Locale.ROOT).replace("-", "_").trim();
        if (!ALLOWED_TYPES.contains(normalized)) {
            throw new IllegalArgumentException(
                    "Invalid weather type '" + type + "'. Allowed values: " + ALLOWED_TYPES);
        }
        return normalized;
    }

    public void validateCoordinates(Double lat, Double lon) {
        if (lat == null || lon == null || Double.isNaN(lat) || Double.isNaN(lon)
                || lat < -90.0 || lat > 90.0 || lon < -180.0 || lon > 180.0) {
            throw new IllegalArgumentException(
                    "Invalid coordinates: latitude must be in [-90, 90] and longitude in [-180, 180]");
        }
    }

    private String coordCacheKey(double lat, double lon) {
        return String.format(Locale.ROOT, "%.2f_%.2f", lat, lon);
    }

    private void putForecastCache(double lat, double lon, Map<String, Object> forecast) {
        if (forecastCache.size() >= FORECAST_CACHE_MAX_ENTRIES) {
            forecastCache.entrySet().removeIf(entry -> !entry.getValue().isFresh());
            if (forecastCache.size() >= FORECAST_CACHE_MAX_ENTRIES) {
                forecastCache.clear();
            }
        }
        forecastCache.put(coordCacheKey(lat, lon), new CachedForecast(forecast, Instant.now()));
    }

    private Map<String, Object> getCachedForecast(double lat, double lon) {
        String key = coordCacheKey(lat, lon);
        CachedForecast cached = forecastCache.get(key);
        if (cached != null) {
            if (cached.isFresh()) {
                return cached.data();
            }
            forecastCache.remove(key);
        }
        return null;
    }

    public Map<String, Object> geocodeCity(String cityName) {
        if (cityName == null || cityName.trim().isEmpty()) {
            throw new IllegalArgumentException("City name cannot be empty");
        }

        String cleanedName = cityName.replaceAll("[^a-zA-Z0-9\\s,-]", "");
        String[] tokens = cleanedName.trim().split("[\\s,-]+");
        if (tokens.length == 0 || tokens[0].isEmpty()) {
            throw new IllegalArgumentException("City name cannot be empty");
        }

        StringBuilder regexPatternBuilder = new StringBuilder();
        for (int i = 0; i < tokens.length; i++) {
            if (i > 0) {
                regexPatternBuilder.append(".*");
            }
            regexPatternBuilder.append(Pattern.quote(tokens[i].toLowerCase(Locale.ROOT)));
        }
        Pattern pattern = Pattern.compile(regexPatternBuilder.toString(), Pattern.CASE_INSENSITIVE);

        String apiSearchTerm = cityName.contains(",") ? cityName.split(",")[0].trim() : cityName.trim();

        // Try OpenWeather first when API key is configured
        if (hasOpenWeatherApiKey()) {
            try {
                URI geocodeUri = buildQueryUri("https://api.openweathermap.org/geo/1.0/direct",
                        params("q", apiSearchTerm, "limit", 10, "appid", openWeatherApiKey));
                ResponseEntity<List> response = restTemplate.getForEntity(geocodeUri, List.class);
                if (response.getStatusCode().is2xxSuccessful() && response.getBody() != null
                        && !response.getBody().isEmpty()) {
                    List<Map<String, Object>> results = (List<Map<String, Object>>) response.getBody();
                    Map<String, Object> bestMatch = findBestMatchOpenWeather(results, tokens[0], pattern);
                    if (bestMatch != null) {
                        return bestMatch;
                    }
                }
            } catch (Exception e) {
                log.warn("OpenWeather geocoding failed, falling back to Open-Meteo: {}", e.getMessage());
            }
        }

        // Fallback to Open-Meteo Geocoding
        try {
            URI openMeteoGeocodeUri = buildQueryUri("https://geocoding-api.open-meteo.com/v1/search",
                    params("name", apiSearchTerm, "count", 20, "language", "en", "format", "json"));
            Map<String, Object> response = restTemplate.getForObject(openMeteoGeocodeUri, Map.class);
            if (response != null && response.containsKey("results")) {
                List<Map<String, Object>> results = (List<Map<String, Object>>) response.get("results");
                if (results != null && !results.isEmpty()) {
                    Map<String, Object> bestMatch = findBestMatchOpenMeteo(results, tokens[0], pattern);
                    if (bestMatch != null) {
                        return bestMatch;
                    }
                }
            }
        } catch (Exception e) {
            log.error("Open-Meteo fallback geocoding failed: {}", e.getMessage());
        }

        throw new RuntimeException("City not found or geocoding services unavailable: " + cityName);
    }

    private Map<String, Object> findBestMatchOpenWeather(List<Map<String, Object>> results,
            String firstToken, Pattern pattern) {
        Map<String, Object> exactMatch = null;
        Map<String, Object> regexMatch = null;

        for (Map<String, Object> result : results) {
            String name = (String) result.get("name");
            String countryCode = (String) result.get("country");
            String state = (String) result.get("state");

            String countryName = countryCode;
            if (countryCode != null) {
                try {
                    countryName = Locale.of("", countryCode).getDisplayCountry(Locale.US);
                } catch (Exception ignored) {
                    // keep country code
                }
            }

            String fullName = name + ", " + (state != null ? state + ", " : "") + countryName;

            if (name != null && name.equalsIgnoreCase(firstToken) && exactMatch == null) {
                exactMatch = result;
            }
            if (pattern.matcher(fullName).find() && regexMatch == null) {
                regexMatch = result;
            }
        }

        Map<String, Object> selected = exactMatch != null ? exactMatch
                : (regexMatch != null ? regexMatch : results.get(0));

        Map<String, Object> locationData = new HashMap<>();
        locationData.put("latitude", ((Number) selected.get("lat")).doubleValue());
        locationData.put("longitude", ((Number) selected.get("lon")).doubleValue());
        locationData.put("name", selected.get("name"));
        locationData.put("country", selected.get("country"));
        return locationData;
    }

    private Map<String, Object> findBestMatchOpenMeteo(List<Map<String, Object>> results,
            String firstToken, Pattern pattern) {
        Map<String, Object> exactMatch = null;
        Map<String, Object> regexMatch = null;

        for (Map<String, Object> result : results) {
            String name = (String) result.get("name");
            String country = (String) result.get("country");
            String admin1 = (String) result.get("admin1");

            String fullName = name + ", " + (admin1 != null ? admin1 + ", " : "") + (country != null ? country : "");

            if (name != null && name.equalsIgnoreCase(firstToken) && exactMatch == null) {
                exactMatch = result;
            }
            if (pattern.matcher(fullName).find() && regexMatch == null) {
                regexMatch = result;
            }
        }

        Map<String, Object> selected = exactMatch != null ? exactMatch
                : (regexMatch != null ? regexMatch : results.get(0));

        Map<String, Object> locationData = new HashMap<>();
        locationData.put("latitude", ((Number) selected.get("latitude")).doubleValue());
        locationData.put("longitude", ((Number) selected.get("longitude")).doubleValue());
        locationData.put("name", selected.get("name"));
        locationData.put("country", selected.get("country"));
        return locationData;
    }

    public List<Map<String, Object>> searchCities(String query) {
        if (query == null || query.trim().length() < 2) {
            return List.of();
        }

        String cleanedQuery = query.replaceAll("[^a-zA-Z0-9\\s,-]", "");
        String[] tokens = cleanedQuery.trim().split("[\\s,-]+");
        if (tokens.length == 0 || tokens[0].isEmpty()) {
            return List.of();
        }

        StringBuilder regexPatternBuilder = new StringBuilder();
        for (int i = 0; i < tokens.length; i++) {
            if (i > 0) {
                regexPatternBuilder.append(".*");
            }
            regexPatternBuilder.append(Pattern.quote(tokens[i].toLowerCase(Locale.ROOT)));
        }
        Pattern pattern = Pattern.compile(regexPatternBuilder.toString(), Pattern.CASE_INSENSITIVE);

        List<Map<String, Object>> suggestions = new ArrayList<>();

        if (hasOpenWeatherApiKey()) {
            try {
                URI geocodeUri = buildQueryUri("https://api.openweathermap.org/geo/1.0/direct",
                        params("q", query.trim(), "limit", 10, "appid", openWeatherApiKey));
                ResponseEntity<List> response = restTemplate.getForEntity(geocodeUri, List.class);
                if (response.getStatusCode().is2xxSuccessful() && response.getBody() != null) {
                    List<Map<String, Object>> results = (List<Map<String, Object>>) response.getBody();
                    List<Map<String, Object>> exactMatches = new ArrayList<>();
                    List<Map<String, Object>> otherMatches = new ArrayList<>();
                    for (Map<String, Object> res : results) {
                        String name = (String) res.get("name");
                        String state = (String) res.get("state");
                        String countryCode = (String) res.get("country");
                        String countryName = countryCode;
                        if (countryCode != null) {
                            try {
                                countryName = Locale.of("", countryCode).getDisplayCountry(Locale.US);
                            } catch (Exception ignored) {
                                // keep code
                            }
                        }

                        String fullName = name + ", " + (state != null ? state + ", " : "") + countryName;
                        if (pattern.matcher(fullName).find()) {
                            Map<String, Object> sug = new HashMap<>();
                            sug.put("id", "ow-" + res.get("lat") + "-" + res.get("lon"));
                            sug.put("name", name);
                            sug.put("admin1", state);
                            sug.put("country", countryName);
                            sug.put("latitude", res.get("lat"));
                            sug.put("longitude", res.get("lon"));

                            if (name != null && name.equalsIgnoreCase(tokens[0])) {
                                exactMatches.add(sug);
                            } else {
                                otherMatches.add(sug);
                            }
                        }
                    }
                    suggestions.addAll(exactMatches);
                    suggestions.addAll(otherMatches);
                }
            } catch (Exception e) {
                log.warn("OpenWeather search suggestions failed: {}", e.getMessage());
            }
        }

        if (suggestions.size() < 5) {
            try {
                URI openMeteoGeocodeUri = buildQueryUri("https://geocoding-api.open-meteo.com/v1/search",
                        params("name", query.trim(), "count", 20, "language", "en", "format", "json"));
                Map<String, Object> response = restTemplate.getForObject(openMeteoGeocodeUri, Map.class);
                if (response != null && response.containsKey("results")) {
                    List<Map<String, Object>> results = (List<Map<String, Object>>) response.get("results");
                    if (results != null) {
                        List<Map<String, Object>> exactMatches = new ArrayList<>();
                        List<Map<String, Object>> otherMatches = new ArrayList<>();
                        for (Map<String, Object> res : results) {
                            String name = (String) res.get("name");
                            String admin1 = (String) res.get("admin1");
                            String country = (String) res.get("country");

                            String fullName = name + ", " + (admin1 != null ? admin1 + ", " : "")
                                    + (country != null ? country : "");
                            if (pattern.matcher(fullName).find()) {
                                boolean duplicate = false;
                                double lat = ((Number) res.get("latitude")).doubleValue();
                                double lon = ((Number) res.get("longitude")).doubleValue();
                                for (Map<String, Object> existing : suggestions) {
                                    Object existingName = existing.get("name");
                                    Object existingCountry = existing.get("country");

                                    boolean nameMatches = (existingName != null && name != null
                                            && existingName.toString().equalsIgnoreCase(name))
                                            || (existingName == null && name == null);

                                    boolean countryMatches = (existingCountry != null && country != null
                                            && existingCountry.toString().equalsIgnoreCase(country))
                                            || (existingCountry == null && country == null);

                                    if (nameMatches && countryMatches) {
                                        duplicate = true;
                                        break;
                                    }
                                }
                                if (!duplicate) {
                                    Map<String, Object> sug = new HashMap<>();
                                    sug.put("id", "om-" + res.get("id"));
                                    sug.put("name", name);
                                    sug.put("admin1", admin1);
                                    sug.put("country", country);
                                    sug.put("latitude", lat);
                                    sug.put("longitude", lon);

                                    if (name != null && name.equalsIgnoreCase(tokens[0])) {
                                        exactMatches.add(sug);
                                    } else {
                                        otherMatches.add(sug);
                                    }
                                }
                            }
                        }
                        suggestions.addAll(exactMatches);
                        suggestions.addAll(otherMatches);
                    }
                }
            } catch (Exception e) {
                log.warn("Open-Meteo search suggestions failed: {}", e.getMessage());
            }
        }

        return suggestions.size() > 5 ? suggestions.subList(0, 5) : suggestions;
    }

    private int mapOpenWeatherIdToWmoCode(int owId) {
        if (owId >= 200 && owId < 300) {
            return 95; // Thunderstorm
        }
        if (owId >= 300 && owId < 400) {
            return 51; // Drizzle
        }
        if (owId >= 500 && owId < 600) {
            return 61; // Rain
        }
        if (owId >= 600 && owId < 700) {
            return 71; // Snow
        }
        if (owId >= 700 && owId < 800) {
            return 45; // Fog
        }
        if (owId == 800) {
            return 0; // Clear
        }
        return 3; // Cloudy
    }

    private Map<String, Object> fetchMlPredictions(double lat, double lon) {
        URI predictUri = UriComponentsBuilder
                .fromHttpUrl(mlServiceUrl + "/api/ml/predict")
                .queryParam("latitude", lat)
                .queryParam("longitude", lon)
                .encode()
                .build()
                .toUri();
        Map<String, Object> mlPredictions = restTemplate.getForObject(predictUri, Map.class);
        return mlPredictions != null ? mlPredictions : new HashMap<>();
    }

    private void upsertQueryHistory(String resolvedName, double lat, double lon,
            Map<String, Object> currentWeather, Map<String, Object> mlPredictions) {
        // Update the most recent row for this city (case-insensitive) or insert a new one. Any historical
        // duplicates are collapsed at read time by WeatherQueryRepository.findRecentDistinctCities().
        WeatherQuery query = repository.findFirstByCityNameIgnoreCaseOrderByQueriedAtDesc(resolvedName)
                .orElseGet(WeatherQuery::new);

        query.setCityName(resolvedName);
        query.setLatitude(lat);
        query.setLongitude(lon);
        query.setQueriedAt(LocalDateTime.now());

        Double predictedMean = null;
        if (mlPredictions != null && mlPredictions.containsKey("predictions")) {
            List<Map<String, Object>> preds = (List<Map<String, Object>>) mlPredictions.get("predictions");
            if (preds != null && !preds.isEmpty() && preds.get(0).get("ml_pred") instanceof Number n) {
                predictedMean = n.doubleValue();
            }
        }
        query.setTempPredictedMean(predictedMean);
        query.setDescription(
                "Temp: " + currentWeather.get("temperature") + "°C, Wind: " + currentWeather.get("windspeed") + "km/h");

        repository.save(query);
    }

    public Map<String, Object> getForecastAndPredictions(String cityName) {
        return getForecastAndPredictions(cityName, null, null);
    }

    public Map<String, Object> getForecastAndPredictions(String cityName, Double customLat, Double customLon) {
        Double lat;
        Double lon;
        String resolvedName;

        if (customLat != null && customLon != null) {
            validateCoordinates(customLat, customLon);
            if (cityName == null || cityName.trim().isEmpty()) {
                throw new IllegalArgumentException("City name cannot be empty");
            }
            lat = customLat;
            lon = customLon;
            resolvedName = cityName.trim();
        } else {
            Map<String, Object> locationData = geocodeCity(cityName);
            lat = ((Number) locationData.get("latitude")).doubleValue();
            lon = ((Number) locationData.get("longitude")).doubleValue();
            resolvedName = locationData.get("name") + ", " + locationData.get("country");
        }

        // 2. Fetch current weather from OpenWeather (if key configured), falling back to Open-Meteo
        Map<String, Object> openWeatherData = null;
        if (hasOpenWeatherApiKey()) {
            try {
                URI openWeatherUri = UriComponentsBuilder
                        .fromHttpUrl("https://api.openweathermap.org/data/2.5/weather")
                        .queryParam("lat", lat)
                        .queryParam("lon", lon)
                        .queryParam("appid", openWeatherApiKey)
                        .queryParam("units", "metric")
                        .encode()
                        .build()
                        .toUri();
                openWeatherData = restTemplate.getForObject(openWeatherUri, Map.class);
            } catch (Exception e) {
                log.warn("Failed to fetch current weather from OpenWeather: {}", e.getMessage());
            }
        }

        Map<String, Object> weatherData = new HashMap<>();
        Map<String, Object> currentWeather = new HashMap<>();

        if (openWeatherData != null && openWeatherData.containsKey("main")) {
            Map<String, Object> main = (Map<String, Object>) openWeatherData.get("main");
            Map<String, Object> wind = (Map<String, Object>) openWeatherData.get("wind");
            List<Map<String, Object>> weatherList = (List<Map<String, Object>>) openWeatherData.get("weather");

            currentWeather.put("temperature", main.get("temp"));

            if (wind != null && wind.get("speed") instanceof Number speed) {
                currentWeather.put("windspeed", Math.round(speed.doubleValue() * 3.6 * 10.0) / 10.0);
            } else {
                currentWeather.put("windspeed", 0.0);
            }

            if (weatherList != null && !weatherList.isEmpty() && weatherList.get(0).get("id") instanceof Number owId) {
                currentWeather.put("weathercode", mapOpenWeatherIdToWmoCode(owId.intValue()));
            } else {
                currentWeather.put("weathercode", 0);
            }

            currentWeather.put("time", LocalDateTime.now().toString());
        } else {
            try {
                URI openMeteoUri = UriComponentsBuilder
                        .fromHttpUrl("https://api.open-meteo.com/v1/forecast")
                        .queryParam("latitude", lat)
                        .queryParam("longitude", lon)
                        .queryParam("current_weather", true)
                        .encode()
                        .build()
                        .toUri();
                Map<String, Object> openMeteoData = restTemplate.getForObject(openMeteoUri, Map.class);
                if (openMeteoData != null && openMeteoData.containsKey("current_weather")) {
                    Map<String, Object> cw = (Map<String, Object>) openMeteoData.get("current_weather");
                    currentWeather.put("temperature", cw.get("temperature"));
                    currentWeather.put("windspeed", cw.get("windspeed"));
                    currentWeather.put("weathercode", cw.get("weathercode"));
                    currentWeather.put("time", cw.get("time"));
                } else {
                    throw new RuntimeException("Empty response from Open-Meteo current weather");
                }
            } catch (Exception e2) {
                log.warn("Failed to fetch current weather from Open-Meteo fallback: {}", e2.getMessage());
                currentWeather.put("temperature", 0.0);
                currentWeather.put("windspeed", 0.0);
                currentWeather.put("weathercode", 0);
                currentWeather.put("time", LocalDateTime.now().toString());
            }
        }
        weatherData.put("current_weather", currentWeather);

        // 3. Fetch predictions from ML service (global model + per-city fine-tuning handled inside /predict)
        Map<String, Object> mlPredictions = new HashMap<>();
        try {
            mlPredictions = fetchMlPredictions(lat, lon);
        } catch (Exception e) {
            log.warn("Failed to fetch predictions from ML service: {}", e.getMessage());
        }

        // 4. Signal user activity to consolidated AI service so background crawlers yield CPU
        try {
            restTemplate.postForObject(aiServiceUrl + "/api/ai/activity", null, Void.class);
        } catch (Exception e) {
            log.debug("Could not signal user activity to AI service: {}", e.getMessage());
        }

        // 5. Upsert query history in PostgreSQL without loading full table into memory
        try {
            upsertQueryHistory(resolvedName, lat, lon, currentWeather, mlPredictions);
        } catch (Exception e) {
            log.warn("Failed to save query history: {}", e.getMessage());
        }

        // 6. Merge, cache briefly for subsequent /insights requests, and return
        Map<String, Object> result = new HashMap<>();
        result.put("location", resolvedName);
        result.put("latitude", lat);
        result.put("longitude", lon);
        result.put("weather", weatherData);
        result.put("ml", mlPredictions);

        putForecastCache(lat, lon, result);
        return result;
    }

    public byte[] getForecastChart(Double lat, Double lon) {
        return getForecastChart(lat, lon, "temperature");
    }

    public byte[] getForecastChart(Double lat, Double lon, String type) {
        validateCoordinates(lat, lon);
        String normalizedType = normalizeAndValidateType(type);
        URI chartUri = UriComponentsBuilder
                .fromHttpUrl(mlServiceUrl + "/api/ml/chart")
                .queryParam("latitude", lat)
                .queryParam("longitude", lon)
                .queryParam("chart_type", normalizedType)
                .encode()
                .build()
                .toUri();
        try {
            return restTemplate.getForObject(chartUri, byte[].class);
        } catch (Exception e) {
            throw new RuntimeException("Failed to fetch forecast chart from ML service", e);
        }
    }

    public List<WeatherQuery> getQueryHistory() {
        return repository.findRecentDistinctCities();
    }

    /**
     * Resolve forecast payload for /insights without re-running OpenWeather or mutating DB history.
     * Order: caller-provided payload -> short-TTL in-memory cache -> lightweight ML-only /predict fetch.
     */
    private Map<String, Object> resolveForecastForInsights(String city, double lat, double lon,
            Map<String, Object> providedForecast) {
        if (providedForecast != null && providedForecast.containsKey("ml")) {
            Map<String, Object> payload = new HashMap<>(providedForecast);
            payload.putIfAbsent("location", city);
            payload.putIfAbsent("latitude", lat);
            payload.putIfAbsent("longitude", lon);
            payload.putIfAbsent("weather", Map.of());
            return payload;
        }

        Map<String, Object> cached = getCachedForecast(lat, lon);
        if (cached != null) {
            return cached;
        }

        Map<String, Object> mlPredictions = new HashMap<>();
        try {
            mlPredictions = fetchMlPredictions(lat, lon);
        } catch (Exception e) {
            log.warn("Lightweight ML fetch for insights failed for ({}, {}): {}", lat, lon, e.getMessage());
        }

        Map<String, Object> lightForecast = new HashMap<>();
        lightForecast.put("location", city);
        lightForecast.put("latitude", lat);
        lightForecast.put("longitude", lon);
        lightForecast.put("weather", Map.of());
        lightForecast.put("ml", mlPredictions);
        if (!mlPredictions.isEmpty()) {
            // Never cache a failed/empty ML fetch, otherwise insights would be stale-empty for the whole TTL.
            putForecastCache(lat, lon, lightForecast);
        }
        return lightForecast;
    }

    public ResponseEntity<String> getWeatherInsights(String city, Double lat, Double lon, String type,
            Map<String, Object> providedForecast) {
        if (city == null || city.trim().isEmpty()) {
            throw new IllegalArgumentException("City name cannot be empty");
        }
        validateCoordinates(lat, lon);
        String normalizedType = normalizeAndValidateType(type);

        Map<String, Object> forecastPayload = resolveForecastForInsights(city.trim(), lat, lon, providedForecast);

        URI insightsUri = buildQueryUri(aiServiceUrl + "/api/ai/insights",
                params("city", city.trim(), "latitude", lat, "longitude", lon, "type", normalizedType));
        try {
            ResponseEntity<String> resp = aiRestTemplate.postForEntity(insightsUri, forecastPayload, String.class);
            if (resp.getStatusCode() == HttpStatus.OK || resp.getStatusCode() == HttpStatus.ACCEPTED) {
                return resp;
            }
            throw new RuntimeException("Unexpected status from AI service: " + resp.getStatusCode());
        } catch (Exception e) {
            throw new RuntimeException("Failed to fetch weather insights from AI service: " + e.getMessage(), e);
        }
    }

    public ResponseEntity<String> getWeatherInsightsStatus(String city, Double lat, Double lon, String type) {
        if (city == null || city.trim().isEmpty()) {
            throw new IllegalArgumentException("City name cannot be empty");
        }
        validateCoordinates(lat, lon);
        String normalizedType = normalizeAndValidateType(type);

        URI statusUri = buildQueryUri(aiServiceUrl + "/api/ai/insights/status",
                params("city", city.trim(), "latitude", lat, "longitude", lon, "type", normalizedType));
        try {
            return restTemplate.getForEntity(statusUri, String.class);
        } catch (HttpClientErrorException.NotFound e) {
            return ResponseEntity.status(HttpStatus.NOT_FOUND).body(e.getResponseBodyAsString());
        } catch (Exception e) {
            throw new RuntimeException("Failed to poll AI insights status: " + e.getMessage(), e);
        }
    }
}
