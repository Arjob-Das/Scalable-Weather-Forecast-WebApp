package com.weatherapp.backend.service;

import com.weatherapp.backend.model.WeatherQuery;
import com.weatherapp.backend.repository.WeatherQueryRepository;
import jakarta.annotation.PreDestroy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.lang.Nullable;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.web.client.HttpClientErrorException;
import org.springframework.web.client.HttpServerErrorException;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.util.UriComponentsBuilder;

import java.net.URI;
import java.time.Instant;
import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.regex.Pattern;

@Service
@SuppressWarnings("unchecked")
public class WeatherService {

    private static final Logger log = LoggerFactory.getLogger(WeatherService.class);
    private static final int MAX_CITY_NAME_DB_LENGTH = 200;
    private static final int MAX_TYPE_PARAM_LENGTH = 50;
    private static final Pattern ISO_OFFSET_SUFFIX_PATTERN =
            Pattern.compile("[Tt].*([Zz]|[+-]\\d{2}(:?\\d{2})?)$");
    private static final Set<String> ALLOWED_TYPES = Set.of(
            "temperature", "humidity", "precipitation", "wind_radiation");

    private final WeatherQueryRepository repository;
    private final RestTemplate restTemplate;
    // Dedicated RestTemplate for AI service with a generous read timeout (CPU LLM inference)
    private final RestTemplate aiRestTemplate;
    // Dedicated RestTemplate with short timeouts for lightweight /insights/status polling
    private final RestTemplate statusRestTemplate;
    // Dedicated RestTemplate with short timeouts for best-effort activity pings
    private final RestTemplate activityRestTemplate;
    private final ExecutorService activityExecutor;
    private final GeocodingService geocodingService;
    private final TransactionTemplate transactionTemplate;

    @Value("${ml.service.url:http://localhost:8000}")
    private String mlServiceUrl;

    @Value("${openweather.api.key:}")
    private String openWeatherApiKey;

    @Value("${ai.service.url:http://localhost:8010}")
    private String aiServiceUrl;

    @Value("${ai.service.temperature.url:${ai.service.url:http://localhost:8010}}")
    private String aiTemperatureUrl;

    @Value("${ai.service.humidity.url:${ai.service.url:http://localhost:8010}}")
    private String aiHumidityUrl;

    @Value("${ai.service.precipitation.url:${ai.service.url:http://localhost:8010}}")
    private String aiPrecipitationUrl;

    @Value("${ai.service.wind-radiation.url:${ai.service.url:http://localhost:8010}}")
    private String aiWindRadiationUrl;

    @Autowired
    public WeatherService(WeatherQueryRepository repository,
            GeocodingService geocodingService,
            @Nullable PlatformTransactionManager transactionManager) {
        this.repository = repository;
        this.geocodingService = geocodingService;
        this.transactionTemplate = transactionManager != null ? new TransactionTemplate(transactionManager) : null;

        SimpleClientHttpRequestFactory defaultFactory = new SimpleClientHttpRequestFactory();
        defaultFactory.setConnectTimeout(10_000);
        defaultFactory.setReadTimeout(120_000);
        this.restTemplate = new RestTemplate(defaultFactory);

        SimpleClientHttpRequestFactory aiFactory = new SimpleClientHttpRequestFactory();
        aiFactory.setConnectTimeout(10_000);
        aiFactory.setReadTimeout(360_000);
        this.aiRestTemplate = new RestTemplate(aiFactory);

        SimpleClientHttpRequestFactory statusFactory = new SimpleClientHttpRequestFactory();
        statusFactory.setConnectTimeout(3_000);
        statusFactory.setReadTimeout(8_000);
        this.statusRestTemplate = new RestTemplate(statusFactory);

        SimpleClientHttpRequestFactory activityFactory = new SimpleClientHttpRequestFactory();
        activityFactory.setConnectTimeout(2_000);
        activityFactory.setReadTimeout(3_000);
        this.activityRestTemplate = new RestTemplate(activityFactory);

        AtomicInteger threadIdx = new AtomicInteger(1);
        ThreadFactory daemonFactory = runnable -> {
            Thread t = new Thread(runnable, "ai-activity-ping-" + threadIdx.getAndIncrement());
            t.setDaemon(true);
            return t;
        };
        this.activityExecutor = new ThreadPoolExecutor(
                2, 4, 60L, TimeUnit.SECONDS,
                new LinkedBlockingQueue<>(32),
                daemonFactory,
                new ThreadPoolExecutor.DiscardPolicy());
    }

    public WeatherService(WeatherQueryRepository repository, GeocodingService geocodingService) {
        this(repository, geocodingService, null);
    }

    @PreDestroy
    public void shutdown() {
        activityExecutor.shutdownNow();
    }

    private static final Pattern APPID_QUERY_PARAM = Pattern.compile("(?i)(appid=)[^&\\s\"']+");

    private String trimmedOpenWeatherKey() {
        return openWeatherApiKey != null ? openWeatherApiKey.trim() : "";
    }

    private boolean hasOpenWeatherKey() {
        String key = trimmedOpenWeatherKey();
        return !key.isEmpty() && !"YOUR_OPENWEATHER_API_KEY".equals(key);
    }

    private static String sanitizeErrorForLog(Throwable e) {
        if (e == null || e.getMessage() == null) {
            return e != null ? e.getClass().getSimpleName() : "unknown";
        }
        String sanitized = APPID_QUERY_PARAM.matcher(e.getMessage()).replaceAll("$1***");
        return sanitized.replace('\r', ' ').replace('\n', ' ');
    }

    private static String truncateByCodePoints(String value, int maxCodePoints) {
        if (value == null) {
            return "";
        }
        String trimmed = value.trim();
        if (trimmed.codePointCount(0, trimmed.length()) <= maxCodePoints) {
            return trimmed;
        }
        int endIndex = trimmed.offsetByCodePoints(0, maxCodePoints);
        return trimmed.substring(0, endIndex);
    }

    private static String stripTrailingSlashes(String url) {
        String out = url.trim();
        while (out.endsWith("/")) {
            out = out.substring(0, out.length() - 1);
        }
        return out;
    }

    private String normalizeAndValidateType(String type) {
        if (type == null || type.isBlank()) {
            return "temperature";
        }
        if (type.length() > MAX_TYPE_PARAM_LENGTH) {
            throw new IllegalArgumentException("type must be at most " + MAX_TYPE_PARAM_LENGTH + " characters");
        }
        String norm = type.toLowerCase(Locale.ROOT).replace("-", "_").trim();
        if (!ALLOWED_TYPES.contains(norm)) {
            throw new IllegalArgumentException("Invalid weather variable type: " + type);
        }
        return norm;
    }

    private String resolveAiBaseUrl(String normalizedType) {
        String raw = switch (normalizedType) {
            case "temperature" -> aiTemperatureUrl;
            case "humidity" -> aiHumidityUrl;
            case "precipitation" -> aiPrecipitationUrl;
            case "wind_radiation" -> aiWindRadiationUrl;
            default -> aiServiceUrl;
        };
        return stripTrailingSlashes(raw);
    }

    private static boolean areCoordinatesNear(double lat1, double lon1, double lat2, double lon2) {
        if (Math.abs(lat1 - lat2) >= 0.05) {
            return false;
        }
        double lonDiff = Math.abs(lon1 - lon2);
        return lonDiff < 0.05 || lonDiff > 359.95;
    }

    private static String normalizeUtcTimestamp(Object rawTime) {
        if (!(rawTime instanceof String s) || s.isBlank()) {
            return Instant.now().toString();
        }
        String trimmed = s.trim();
        if (ISO_OFFSET_SUFFIX_PATTERN.matcher(trimmed).find()) {
            return trimmed;
        }
        return trimmed + "Z";
    }

    public Map<String, Object> geocodeCity(String cityName) {
        return geocodingService.geocodeCity(cityName);
    }

    public List<Map<String, Object>> searchCities(String query) {
        return geocodingService.searchCities(query);
    }

    private int mapOpenWeatherIdToWmoCode(int owId) {
        if (owId >= 200 && owId < 300) return 95; // Thunderstorm
        if (owId >= 300 && owId < 400) return 51; // Drizzle
        if (owId >= 500 && owId < 600) return 61; // Rain
        if (owId >= 600 && owId < 700) return 71; // Snow
        if (owId >= 700 && owId < 800) return 45; // Fog
        if (owId == 800) return 0;                // Clear
        if (owId > 800 && owId <= 804) return 3;  // Cloudy
        return 3;
    }

    public Map<String, Object> getForecastAndPredictions(String cityName) {
        return getForecastAndPredictions(cityName, null, null);
    }

    private void validateCoordinates(Double lat, Double lon) {
        if (lat == null || lon == null) {
            throw new IllegalArgumentException("Both latitude and longitude are required");
        }
        if (!Double.isFinite(lat) || lat < -90.0 || lat > 90.0) {
            throw new IllegalArgumentException("Latitude must be a finite number between -90 and 90");
        }
        if (!Double.isFinite(lon) || lon < -180.0 || lon > 180.0) {
            throw new IllegalArgumentException("Longitude must be a finite number between -180 and 180");
        }
    }

    private String truncateCityName(String name) {
        return truncateByCodePoints(name, MAX_CITY_NAME_DB_LENGTH);
    }

    private String formatResolvedName(Map<String, Object> locationData, String fallbackCityName) {
        String name = locationData.get("name") instanceof String s && !s.isBlank()
                ? s.trim()
                : fallbackCityName.trim();
        String region = locationData.get("admin1") instanceof String s && !s.isBlank()
                ? s.trim()
                : (locationData.get("state") instanceof String s && !s.isBlank() ? s.trim() : null);
        String country = locationData.get("country") instanceof String s && !s.isBlank()
                ? s.trim()
                : null;

        StringBuilder resolved = new StringBuilder(name);
        if (region != null
                && !region.equalsIgnoreCase(name)
                && (country == null || !region.equalsIgnoreCase(country))) {
            resolved.append(", ").append(region);
        }
        if (country != null && !country.equalsIgnoreCase(name)) {
            resolved.append(", ").append(country);
        }
        return truncateCityName(resolved.toString());
    }

    private void dispatchActivityPingsAsync() {
        Set<String> aiUrls = new HashSet<>();
        for (String url : new String[] { aiTemperatureUrl, aiHumidityUrl, aiPrecipitationUrl, aiWindRadiationUrl }) {
            if (url != null && !url.isBlank()) {
                aiUrls.add(stripTrailingSlashes(url));
            }
        }
        for (String url : aiUrls) {
            activityExecutor.execute(() -> {
                try {
                    activityRestTemplate.postForObject(url + "/api/ai/activity", null, Void.class);
                } catch (Exception ex) {
                    log.debug("Activity ping to {} failed: {}", url, sanitizeErrorForLog(ex));
                }
            });
        }
    }

    private void persistQueryHistory(WeatherQuery query, Double lat, Double lon) {
        Runnable op = () -> {
            repository.deleteDuplicates(lat, lon);
            repository.save(query);
        };
        if (transactionTemplate != null) {
            transactionTemplate.executeWithoutResult(status -> op.run());
        } else {
            op.run();
        }
    }

    public Map<String, Object> getForecastAndPredictions(String cityName, Double customLat, Double customLon) {
        if (cityName == null || cityName.isBlank()) {
            throw new IllegalArgumentException("city must not be blank");
        }
        if ((customLat == null) != (customLon == null)) {
            throw new IllegalArgumentException("Both latitude and longitude must be provided together");
        }

        Double lat;
        Double lon;
        String resolvedName;

        if (customLat != null) {
            validateCoordinates(customLat, customLon);
            lat = customLat;
            lon = customLon;
            resolvedName = truncateCityName(cityName);
        } else {
            Map<String, Object> locationData = geocodeCity(cityName);
            Object latObj = locationData != null ? locationData.get("latitude") : null;
            Object lonObj = locationData != null ? locationData.get("longitude") : null;
            if (!(latObj instanceof Number latNum) || !(lonObj instanceof Number lonNum)) {
                throw new UpstreamServiceException(HttpStatus.BAD_GATEWAY, "Invalid coordinates from geocoding service");
            }
            lat = latNum.doubleValue();
            lon = lonNum.doubleValue();
            if (!Double.isFinite(lat) || !Double.isFinite(lon)
                    || lat < -90.0 || lat > 90.0 || lon < -180.0 || lon > 180.0) {
                throw new UpstreamServiceException(HttpStatus.BAD_GATEWAY, "Invalid coordinates from geocoding service");
            }
            resolvedName = formatResolvedName(locationData, cityName);
        }

        Map<String, Object> weatherData = new HashMap<>();
        Map<String, Object> currentWeather = new HashMap<>();
        boolean weatherAvailable = false;

        // Fetch and parse current weather from OpenWeather (when configured)
        if (hasOpenWeatherKey()) {
            try {
                URI openWeatherUri = UriComponentsBuilder
                        .fromHttpUrl("https://api.openweathermap.org/data/2.5/weather")
                        .queryParam("lat", "{lat}")
                        .queryParam("lon", "{lon}")
                        .queryParam("appid", "{appid}")
                        .queryParam("units", "metric")
                        .encode()
                        .buildAndExpand(lat, lon, trimmedOpenWeatherKey())
                        .toUri();
                Map<String, Object> openWeatherData = restTemplate.getForObject(openWeatherUri, Map.class);
                if (openWeatherData != null && openWeatherData.get("main") instanceof Map<?, ?> rawMain) {
                    Map<String, Object> main = (Map<String, Object>) rawMain;
                    Object tempObj = main.get("temp");
                    if (tempObj instanceof Number tempNum && Double.isFinite(tempNum.doubleValue())) {
                        currentWeather.put("temperature", tempNum.doubleValue());

                        if (openWeatherData.get("wind") instanceof Map<?, ?> rawWind
                                && rawWind.get("speed") instanceof Number speedNum
                                && Double.isFinite(speedNum.doubleValue())) {
                            double windMs = speedNum.doubleValue();
                            currentWeather.put("windspeed", Math.round(windMs * 3.6 * 10.0) / 10.0);
                        } else {
                            currentWeather.put("windspeed", null);
                        }

                        if (openWeatherData.get("weather") instanceof List<?> rawWeatherList
                                && !rawWeatherList.isEmpty()
                                && rawWeatherList.get(0) instanceof Map<?, ?> firstWeather
                                && firstWeather.get("id") instanceof Number owIdNum) {
                            currentWeather.put("weathercode", mapOpenWeatherIdToWmoCode(owIdNum.intValue()));
                        } else {
                            currentWeather.put("weathercode", null);
                        }

                        currentWeather.put("time", Instant.now().toString());
                        weatherAvailable = true;
                    }
                }
            } catch (Exception e) {
                log.warn("Failed to fetch/parse current weather from OpenWeather: {}", sanitizeErrorForLog(e));
            }
        }

        // Fallback to Open-Meteo if OpenWeather was not used or failed
        if (!weatherAvailable) {
            try {
                URI openMeteoUri = UriComponentsBuilder
                        .fromHttpUrl("https://api.open-meteo.com/v1/forecast")
                        .queryParam("latitude", "{lat}")
                        .queryParam("longitude", "{lon}")
                        .queryParam("current_weather", true)
                        .encode()
                        .buildAndExpand(lat, lon)
                        .toUri();
                Map<String, Object> openMeteoData = restTemplate.getForObject(openMeteoUri, Map.class);
                if (openMeteoData != null && openMeteoData.get("current_weather") instanceof Map<?, ?> rawCw) {
                    Map<String, Object> cw = (Map<String, Object>) rawCw;
                    Object rawTemp = cw.get("temperature");
                    Object rawWind = cw.get("windspeed");
                    currentWeather.put("temperature",
                            rawTemp instanceof Number n && Double.isFinite(n.doubleValue()) ? n.doubleValue() : null);
                    currentWeather.put("windspeed",
                            rawWind instanceof Number n && Double.isFinite(n.doubleValue()) ? n.doubleValue() : null);
                    currentWeather.put("weathercode", cw.get("weathercode") instanceof Number n ? n.intValue() : null);
                    currentWeather.put("time", normalizeUtcTimestamp(cw.get("time")));
                    weatherAvailable = currentWeather.get("temperature") != null;
                } else {
                    throw new RuntimeException("Empty response from Open-Meteo current weather");
                }
            } catch (Exception e2) {
                log.warn("Failed to fetch current weather from Open-Meteo fallback: {}", sanitizeErrorForLog(e2));
            }
        }
        if (!weatherAvailable) {
            // Keep numeric defaults so legacy frontend dashboards (before CP-5) do not crash on null.toFixed(1),
            // covering both upstream exceptions and HTTP 200 payloads with null temperature.
            currentWeather.put("temperature", 0.0);
            currentWeather.put("windspeed", 0.0);
            currentWeather.put("weathercode", 0);
            currentWeather.putIfAbsent("time", Instant.now().toString());
        }
        weatherData.put("weather_available", weatherAvailable);
        weatherData.put("current_weather", currentWeather);

        // Fetch predictions from ML service
        Map<String, Object> mlPredictions = fetchMlPredictions(lat, lon);

        // Dispatch best-effort user activity pings asynchronously
        dispatchActivityPingsAsync();

        // Persist query history in a single DB transaction strictly after external HTTP calls finish
        Double predictedMean = null;
        if (mlPredictions != null && mlPredictions.get("predictions") instanceof List<?> rawPreds
                && !rawPreds.isEmpty()
                && rawPreds.get(0) instanceof Map<?, ?> firstPred
                && firstPred.get("ml_pred") instanceof Number num
                && Double.isFinite(num.doubleValue())) {
            predictedMean = num.doubleValue();
        }

        if (weatherAvailable || predictedMean != null) {
            WeatherQuery query = new WeatherQuery();
            query.setCityName(resolvedName);
            query.setLatitude(lat);
            query.setLongitude(lon);
            query.setQueriedAt(LocalDateTime.now(ZoneOffset.UTC));
            query.setTempPredictedMean(predictedMean);
            if (weatherAvailable) {
                Object wind = currentWeather.get("windspeed");
                String description = "Temp: " + currentWeather.get("temperature") + "°C";
                if (wind != null) {
                    description += ", Wind: " + wind + "km/h";
                }
                query.setDescription(description);
            } else {
                query.setDescription(null);
            }
            try {
                persistQueryHistory(query, lat, lon);
            } catch (Exception e) {
                log.warn("Failed to persist query history for ({}, {}): {}", lat, lon, sanitizeErrorForLog(e));
            }
        }

        Map<String, Object> result = new HashMap<>();
        result.put("location", resolvedName);
        result.put("latitude", lat);
        result.put("longitude", lon);
        result.put("weather_available", weatherAvailable);
        result.put("weather", weatherData);
        result.put("ml", mlPredictions);
        return result;
    }

    public Map<String, Object> fetchMlPredictions(Double lat, Double lon) {
        try {
            URI predictUri = UriComponentsBuilder
                    .fromHttpUrl(mlServiceUrl)
                    .path("/api/ml/predict")
                    .queryParam("latitude", "{lat}")
                    .queryParam("longitude", "{lon}")
                    .encode()
                    .buildAndExpand(lat, lon)
                    .toUri();
            Map<String, Object> response = restTemplate.getForObject(predictUri, Map.class);
            return response != null ? response : new HashMap<>();
        } catch (Exception e) {
            log.warn("Failed to fetch predictions from ML service: {}", sanitizeErrorForLog(e));
            return new HashMap<>();
        }
    }

    public byte[] getForecastChart(Double lat, Double lon) {
        return getForecastChart(lat, lon, "temperature");
    }

    public byte[] getForecastChart(Double lat, Double lon, String type) {
        validateCoordinates(lat, lon);
        String normalizedType = normalizeAndValidateType(type);
        URI chartUri = UriComponentsBuilder
                .fromHttpUrl(mlServiceUrl)
                .path("/api/ml/chart")
                .queryParam("latitude", "{lat}")
                .queryParam("longitude", "{lon}")
                .queryParam("chart_type", "{type}")
                .encode()
                .buildAndExpand(lat, lon, normalizedType)
                .toUri();
        try {
            byte[] chartBytes = restTemplate.getForObject(chartUri, byte[].class);
            if (chartBytes == null || chartBytes.length == 0) {
                throw new UpstreamServiceException(HttpStatus.BAD_GATEWAY, "Empty forecast chart from ML service");
            }
            return chartBytes;
        } catch (UpstreamServiceException e) {
            throw e;
        } catch (Exception e) {
            log.warn("Failed to fetch forecast chart from ML service: {}", sanitizeErrorForLog(e));
            throw new UpstreamServiceException(HttpStatus.BAD_GATEWAY, "Failed to fetch forecast chart from ML service", e);
        }
    }

    public List<WeatherQuery> getQueryHistory() {
        List<WeatherQuery> recent = repository.findRecentDistinctCities();
        List<WeatherQuery> unique = new ArrayList<>();
        for (WeatherQuery q : recent) {
            String name = q.getCityName();
            Double qLat = q.getLatitude();
            Double qLon = q.getLongitude();
            if (name != null && qLat != null && qLon != null) {
                boolean duplicate = false;
                for (WeatherQuery u : unique) {
                    if (u.getLatitude() != null && u.getLongitude() != null
                            && areCoordinatesNear(u.getLatitude(), u.getLongitude(), qLat, qLon)) {
                        duplicate = true;
                        break;
                    }
                }
                if (!duplicate) {
                    unique.add(q);
                }
            }
        }
        return unique;
    }

    private static final int MAX_AI_CITY_NAME_LENGTH = 100;

    private String truncateForAi(String city) {
        return truncateByCodePoints(city, MAX_AI_CITY_NAME_LENGTH);
    }

    /**
     * Lightweight insights lookup that avoids re-running OpenWeather calls or mutating query history.
     */
    public ResponseEntity<String> getWeatherInsights(String city, Double lat, Double lon, String type) {
        if (city == null || city.isBlank()) {
            throw new IllegalArgumentException("city must not be blank");
        }
        validateCoordinates(lat, lon);
        String normalizedType = normalizeAndValidateType(type);
        String aiCity = truncateForAi(city);
        Map<String, Object> mlPredictions = fetchMlPredictions(lat, lon);
        if (mlPredictions == null || mlPredictions.isEmpty()
                || !(mlPredictions.get("predictions") instanceof List<?> preds)
                || preds.isEmpty()) {
            throw new UpstreamServiceException(
                    HttpStatus.SERVICE_UNAVAILABLE,
                    "ML prediction service is currently unavailable");
        }
        Map<String, Object> payload = new HashMap<>();
        payload.put("location", aiCity);
        payload.put("latitude", lat);
        payload.put("longitude", lon);
        payload.put("weather", Map.of());
        payload.put("ml", mlPredictions);
        return postWeatherInsights(aiCity, lat, lon, normalizedType, payload);
    }

    public ResponseEntity<String> postWeatherInsights(String city, Double lat, Double lon, String type,
            Map<String, Object> forecastData) {
        if (city == null || city.isBlank()) {
            throw new IllegalArgumentException("city must not be blank");
        }
        validateCoordinates(lat, lon);
        String normalizedType = normalizeAndValidateType(type);
        String aiCity = truncateForAi(city);
        Map<String, Object> outboundPayload = forecastData;
        if (forecastData != null && forecastData.get("location") instanceof String loc
                && loc.codePointCount(0, loc.length()) > MAX_AI_CITY_NAME_LENGTH) {
            outboundPayload = new HashMap<>(forecastData);
            outboundPayload.put("location", truncateForAi(loc));
        }
        String baseAiUrl = resolveAiBaseUrl(normalizedType);
        URI insightsUri = UriComponentsBuilder
                .fromHttpUrl(baseAiUrl)
                .path("/api/ai/insights")
                .queryParam("city", "{city}")
                .queryParam("latitude", "{lat}")
                .queryParam("longitude", "{lon}")
                .queryParam("type", "{type}")
                .encode()
                .buildAndExpand(aiCity, lat, lon, normalizedType)
                .toUri();
        try {
            ResponseEntity<String> resp = aiRestTemplate.postForEntity(insightsUri, outboundPayload, String.class);
            if (resp.getStatusCode() == HttpStatus.OK || resp.getStatusCode() == HttpStatus.ACCEPTED) {
                return resp;
            }
            log.warn("Unexpected status from AI service: {}", resp.getStatusCode());
            throw new UpstreamServiceException(HttpStatus.BAD_GATEWAY, "AI insights service returned an unexpected status");
        } catch (UpstreamServiceException e) {
            throw e;
        } catch (HttpServerErrorException.ServiceUnavailable e) {
            log.warn("AI insights service requested retry (503)");
            throw new UpstreamServiceException(HttpStatus.SERVICE_UNAVAILABLE,
                    "AI insights service is temporarily busy. Please retry.", e);
        } catch (Exception e) {
            log.warn("Failed to fetch weather insights from AI service: {}", sanitizeErrorForLog(e));
            throw new UpstreamServiceException(HttpStatus.BAD_GATEWAY, "AI insights service is currently unavailable", e);
        }
    }

    public ResponseEntity<String> getWeatherInsightsStatus(String city, Double lat, Double lon, String type) {
        if (city == null || city.isBlank()) {
            throw new IllegalArgumentException("city must not be blank");
        }
        validateCoordinates(lat, lon);
        String normalizedType = normalizeAndValidateType(type);
        String aiCity = truncateForAi(city);
        String baseAiUrl = resolveAiBaseUrl(normalizedType);
        URI statusUri = UriComponentsBuilder
                .fromHttpUrl(baseAiUrl)
                .path("/api/ai/insights/status")
                .queryParam("city", "{city}")
                .queryParam("latitude", "{lat}")
                .queryParam("longitude", "{lon}")
                .queryParam("type", "{type}")
                .encode()
                .buildAndExpand(aiCity, lat, lon, normalizedType)
                .toUri();
        try {
            return statusRestTemplate.getForEntity(statusUri, String.class);
        } catch (HttpClientErrorException.NotFound nf) {
            return ResponseEntity.status(HttpStatus.NOT_FOUND).body(nf.getResponseBodyAsString());
        } catch (Exception e) {
            log.warn("Failed to poll AI insights status: {}", sanitizeErrorForLog(e));
            throw new UpstreamServiceException(HttpStatus.BAD_GATEWAY, "AI insights status service is currently unavailable", e);
        }
    }
}
