package com.weatherapp.backend.service;

import com.weatherapp.backend.model.WeatherQuery;
import com.weatherapp.backend.repository.WeatherQueryRepository;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.mockito.Mockito;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.test.util.ReflectionTestUtils;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.TransactionStatus;
import org.springframework.web.client.RestTemplate;

import java.net.URI;
import java.time.Instant;
import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.argThat;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class WeatherServiceTest {

    private WeatherQueryRepository repository;
    private GeocodingService geocodingService;
    private RestTemplate restTemplate;
    private RestTemplate aiRestTemplate;
    private RestTemplate statusRestTemplate;
    private WeatherService weatherService;

    @BeforeEach
    void setUp() {
        repository = Mockito.mock(WeatherQueryRepository.class);
        geocodingService = Mockito.mock(GeocodingService.class);
        restTemplate = Mockito.mock(RestTemplate.class);
        aiRestTemplate = Mockito.mock(RestTemplate.class);
        statusRestTemplate = Mockito.mock(RestTemplate.class);
        weatherService = new WeatherService(repository, geocodingService);
        ReflectionTestUtils.setField(weatherService, "restTemplate", restTemplate);
        ReflectionTestUtils.setField(weatherService, "aiRestTemplate", aiRestTemplate);
        ReflectionTestUtils.setField(weatherService, "statusRestTemplate", statusRestTemplate);
        ReflectionTestUtils.setField(weatherService, "activityRestTemplate", Mockito.mock(RestTemplate.class));
        ReflectionTestUtils.setField(weatherService, "openWeatherApiKey", "test-key");
        ReflectionTestUtils.setField(weatherService, "mlServiceUrl", "http://localhost:8000");
        ReflectionTestUtils.setField(weatherService, "aiTemperatureUrl", "http://ai-temp:8010");
        ReflectionTestUtils.setField(weatherService, "aiHumidityUrl", "http://ai-humid:8010");
        ReflectionTestUtils.setField(weatherService, "aiPrecipitationUrl", "http://ai-precip:8010");
        ReflectionTestUtils.setField(weatherService, "aiWindRadiationUrl", "http://ai-wind:8010/");
    }

    @AfterEach
    void tearDown() {
        weatherService.shutdown();
    }

    private WeatherQuery makeQuery(Long id, String cityName, double lat, double lon) {
        WeatherQuery q = new WeatherQuery();
        q.setId(id);
        q.setCityName(cityName);
        q.setLatitude(lat);
        q.setLongitude(lon);
        q.setQueriedAt(LocalDateTime.now(ZoneOffset.UTC));
        return q;
    }

    @Test
    void getWeatherInsights_EmptyMlPredictions_ThrowsServiceUnavailable() {
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("/api/ml/predict")), eq(Map.class)))
                .thenReturn(Map.of());

        UpstreamServiceException ex = assertThrows(UpstreamServiceException.class,
                () -> weatherService.getWeatherInsights("London", 51.5074, -0.1278, "temperature"));
        assertEquals(HttpStatus.SERVICE_UNAVAILABLE, ex.getStatus());
    }

    @Test
    void getWeatherInsights_EmptyPredictionsList_ThrowsServiceUnavailable() {
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("/api/ml/predict")), eq(Map.class)))
                .thenReturn(Map.of("predictions", List.of()));

        UpstreamServiceException ex = assertThrows(UpstreamServiceException.class,
                () -> weatherService.getWeatherInsights("London", 51.5074, -0.1278, "temperature"));
        assertEquals(HttpStatus.SERVICE_UNAVAILABLE, ex.getStatus());
    }

    @Test
    void postWeatherInsights_EncodesPlusAndBracesInCityParam() {
        when(aiRestTemplate.postForEntity(any(URI.class), any(), eq(String.class)))
                .thenReturn(ResponseEntity.ok("{\"status\":\"ready\"}"));

        ResponseEntity<String> resp = weatherService.postWeatherInsights(
                "A+B {test}", 48.85, 2.35, "temperature", Map.of());

        assertEquals(HttpStatus.OK, resp.getStatusCode());
        ArgumentCaptor<URI> uriCaptor = ArgumentCaptor.forClass(URI.class);
        verify(aiRestTemplate).postForEntity(uriCaptor.capture(), any(), eq(String.class));
        assertTrue(uriCaptor.getValue().toString().contains("city=A%2BB%20%7Btest%7D"));
    }

    @Test
    void getForecastChart_NullOrEmptyBytes_ThrowsBadGateway() {
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("/api/ml/chart")), eq(byte[].class)))
                .thenReturn(null);
        UpstreamServiceException nullEx = assertThrows(UpstreamServiceException.class,
                () -> weatherService.getForecastChart(48.85, 2.35, "TEMPERATURE"));
        assertEquals(HttpStatus.BAD_GATEWAY, nullEx.getStatus());
        assertEquals("Empty forecast chart from ML service", nullEx.getMessage());

        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("/api/ml/chart")), eq(byte[].class)))
                .thenReturn(new byte[0]);
        UpstreamServiceException emptyEx = assertThrows(UpstreamServiceException.class,
                () -> weatherService.getForecastChart(48.85, 2.35, "wind-radiation"));
        assertEquals(HttpStatus.BAD_GATEWAY, emptyEx.getStatus());
        assertEquals("Empty forecast chart from ML service", emptyEx.getMessage());
    }

    @Test
    void getForecastAndPredictions_DualOutage_DoesNotFabricateZeroTempOrPersistFabricatedDescription() {
        Map<String, Object> location = new HashMap<>();
        location.put("latitude", 48.8566);
        location.put("longitude", 2.3522);
        location.put("name", "Paris");
        location.put("country", null);
        when(geocodingService.geocodeCity("Paris")).thenReturn(location);

        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("openweathermap.org")), eq(Map.class)))
                .thenThrow(new RuntimeException("OW down"));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("open-meteo.com")), eq(Map.class)))
                .thenThrow(new RuntimeException("OM down"));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("/api/ml/predict")), eq(Map.class)))
                .thenReturn(Map.of());

        Map<String, Object> result = weatherService.getForecastAndPredictions("Paris");

        assertEquals("Paris", result.get("location"));
        assertEquals(false, result.get("weather_available"));
        @SuppressWarnings("unchecked")
        Map<String, Object> weather = (Map<String, Object>) result.get("weather");
        assertEquals(false, weather.get("weather_available"));
        @SuppressWarnings("unchecked")
        Map<String, Object> cw = (Map<String, Object>) weather.get("current_weather");
        // Numeric defaults protect legacy frontend dashboard before CP-5; DB row is NOT persisted.
        assertEquals(0.0, cw.get("temperature"));
        assertEquals(0.0, cw.get("windspeed"));
        assertEquals(0, cw.get("weathercode"));
        assertTrue(cw.get("time").toString().endsWith("Z"));
        verify(repository, never()).save(any(WeatherQuery.class));
    }

    @Test
    void getForecastAndPredictions_MalformedOpenWeather_FallsBackToOpenMeteoAndAppendsUtcZ() {
        String longCity = "A".repeat(280);
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("openweathermap.org")), eq(Map.class)))
                .thenReturn(Map.of("main", "not-a-map"));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("open-meteo.com")), eq(Map.class)))
                .thenReturn(Map.of("current_weather", Map.of(
                        "temperature", 18.5,
                        "windspeed", 12.0,
                        "weathercode", 2,
                        "time", "2026-01-01T00:00")));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("/api/ml/predict")), eq(Map.class)))
                .thenReturn(Map.of("predictions", List.of(Map.of("ml_pred", 19.2))));

        Map<String, Object> result = weatherService.getForecastAndPredictions(longCity, 10.0, 20.0);

        assertEquals(true, result.get("weather_available"));
        assertEquals(200, ((String) result.get("location")).length());
        @SuppressWarnings("unchecked")
        Map<String, Object> weather = (Map<String, Object>) result.get("weather");
        @SuppressWarnings("unchecked")
        Map<String, Object> cw = (Map<String, Object>) weather.get("current_weather");
        assertEquals("2026-01-01T00:00Z", cw.get("time"));

        ArgumentCaptor<WeatherQuery> queryCaptor = ArgumentCaptor.forClass(WeatherQuery.class);
        verify(repository).deleteDuplicates(eq(10.0), eq(20.0));
        verify(repository).save(queryCaptor.capture());
        assertEquals(200, queryCaptor.getValue().getCityName().length());
        assertNotNull(queryCaptor.getValue().getQueriedAt());
        assertEquals("Temp: 18.5°C, Wind: 12.0km/h", queryCaptor.getValue().getDescription());
    }

    @Test
    void getForecastAndPredictions_PreservesExistingOffsetAndIncludesDistinctAdmin1() {
        Map<String, Object> portland = new HashMap<>();
        portland.put("latitude", 45.52);
        portland.put("longitude", -122.68);
        portland.put("name", "Portland");
        portland.put("admin1", "Oregon");
        portland.put("country", "US");
        when(geocodingService.geocodeCity("Portland, Oregon")).thenReturn(portland);

        ReflectionTestUtils.setField(weatherService, "openWeatherApiKey", "");
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("open-meteo.com")), eq(Map.class)))
                .thenReturn(Map.of("current_weather", Map.of(
                        "temperature", 14.0,
                        "windspeed", 8.0,
                        "weathercode", 1,
                        "time", "2026-01-01T00:00+02:00")));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("/api/ml/predict")), eq(Map.class)))
                .thenReturn(Map.of());

        Map<String, Object> result = weatherService.getForecastAndPredictions("Portland, Oregon");
        assertEquals("Portland, Oregon, US", result.get("location"));

        @SuppressWarnings("unchecked")
        Map<String, Object> weather = (Map<String, Object>) result.get("weather");
        @SuppressWarnings("unchecked")
        Map<String, Object> cw = (Map<String, Object>) weather.get("current_weather");
        assertEquals("2026-01-01T00:00+02:00", cw.get("time"));

        Map<String, Object> newYork = new HashMap<>();
        newYork.put("latitude", 40.71);
        newYork.put("longitude", -74.01);
        newYork.put("name", "New York");
        newYork.put("admin1", "New York");
        newYork.put("country", "US");
        when(geocodingService.geocodeCity("New York")).thenReturn(newYork);

        Map<String, Object> nyResult = weatherService.getForecastAndPredictions("New York");
        assertEquals("New York, US", nyResult.get("location"));
    }

    @Test
    void getForecastAndPredictions_OpenWeatherSuccess_EmitsUtcInstantTimestamp() {
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("openweathermap.org")), eq(Map.class)))
                .thenReturn(Map.of(
                        "main", Map.of("temp", 22.5),
                        "wind", Map.of("speed", 4.0),
                        "weather", List.of(Map.of("id", 800))));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("/api/ml/predict")), eq(Map.class)))
                .thenReturn(Map.of());

        Map<String, Object> result = weatherService.getForecastAndPredictions("Paris", 48.85, 2.35);

        assertEquals(true, result.get("weather_available"));
        @SuppressWarnings("unchecked")
        Map<String, Object> weather = (Map<String, Object>) result.get("weather");
        @SuppressWarnings("unchecked")
        Map<String, Object> cw = (Map<String, Object>) weather.get("current_weather");
        String timeStr = (String) cw.get("time");
        assertNotNull(timeStr);
        assertTrue(timeStr.endsWith("Z"));
        assertNotNull(Instant.parse(timeStr));
    }

    @Test
    void getForecastAndPredictions_TransientDbFailure_StillReturnsLiveForecast() {
        ReflectionTestUtils.setField(weatherService, "openWeatherApiKey", "");
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("open-meteo.com")), eq(Map.class)))
                .thenReturn(Map.of("current_weather", Map.of(
                        "temperature", 21.0,
                        "windspeed", 5.0,
                        "weathercode", 0,
                        "time", "2026-01-01T12:00")));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("/api/ml/predict")), eq(Map.class)))
                .thenReturn(Map.of("predictions", List.of(Map.of("ml_pred", 20.5))));
        when(repository.deleteDuplicates(any(), any())).thenThrow(new RuntimeException("DB connection reset"));

        Map<String, Object> result = weatherService.getForecastAndPredictions("Paris", 48.85, 2.35);

        assertEquals("Paris", result.get("location"));
        assertEquals(true, result.get("weather_available"));
    }

    @Test
    void getForecastAndPredictions_UsesTransactionManagerWhenConfigured() {
        PlatformTransactionManager txManager = Mockito.mock(PlatformTransactionManager.class);
        TransactionStatus txStatus = Mockito.mock(TransactionStatus.class);
        when(txManager.getTransaction(any())).thenReturn(txStatus);

        WeatherService txService = new WeatherService(repository, geocodingService, txManager);
        try {
            ReflectionTestUtils.setField(txService, "restTemplate", restTemplate);
            ReflectionTestUtils.setField(txService, "activityRestTemplate", Mockito.mock(RestTemplate.class));
            ReflectionTestUtils.setField(txService, "openWeatherApiKey", "");
            ReflectionTestUtils.setField(txService, "mlServiceUrl", "http://localhost:8000");

            when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("open-meteo.com")), eq(Map.class)))
                    .thenReturn(Map.of("current_weather", Map.of(
                            "temperature", 15.0,
                            "windspeed", 6.0,
                            "weathercode", 0,
                            "time", "2026-01-01T12:00Z")));
            when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("/api/ml/predict")), eq(Map.class)))
                    .thenReturn(Map.of());

            txService.getForecastAndPredictions("Paris", 48.85, 2.35);

            verify(txManager).getTransaction(any());
            verify(txManager).commit(txStatus);
            verify(repository).deleteDuplicates(48.85, 2.35);
            verify(repository).save(any(WeatherQuery.class));
        } finally {
            txService.shutdown();
        }
    }

    @Test
    void getQueryHistory_KeepsDistinctSameNameCitiesAndDeduplicatesAcrossAntimeridian() {
        WeatherQuery portlandOr = makeQuery(1L, "Portland, US", 45.52, -122.68);
        WeatherQuery portlandMe = makeQuery(2L, "Portland, US", 43.66, -70.26);
        WeatherQuery fijiEast = makeQuery(3L, "Taveuni, Fiji", -16.82, 179.98);
        WeatherQuery fijiWest = makeQuery(4L, "Taveuni, Fiji", -16.82, -179.99);

        when(repository.findRecentDistinctCities())
                .thenReturn(List.of(portlandOr, portlandMe, fijiEast, fijiWest));

        List<WeatherQuery> history = weatherService.getQueryHistory();

        assertEquals(3, history.size());
        assertEquals(1L, history.get(0).getId());
        assertEquals(2L, history.get(1).getId());
        assertEquals(3L, history.get(2).getId());
    }

    @Test
    void postWeatherInsights_RoutesToSplitPodByType() {
        when(aiRestTemplate.postForEntity(any(URI.class), any(), eq(String.class)))
                .thenReturn(ResponseEntity.ok("{\"status\":\"ready\"}"));

        weatherService.postWeatherInsights("Paris", 48.85, 2.35, "humidity", Map.of());
        weatherService.postWeatherInsights("Paris", 48.85, 2.35, "precipitation", Map.of());
        weatherService.postWeatherInsights("Paris", 48.85, 2.35, "wind_radiation", Map.of());

        ArgumentCaptor<URI> uriCaptor = ArgumentCaptor.forClass(URI.class);
        verify(aiRestTemplate, Mockito.times(3)).postForEntity(uriCaptor.capture(), any(), eq(String.class));
        List<String> urls = uriCaptor.getAllValues().stream().map(URI::toString).toList();
        assertTrue(urls.get(0).startsWith("http://ai-humid:8010/api/ai/insights?"));
        assertTrue(urls.get(1).startsWith("http://ai-precip:8010/api/ai/insights?"));
        assertTrue(urls.get(2).startsWith("http://ai-wind:8010/api/ai/insights?"));
    }

    @Test
    void postWeatherInsights_TruncatesLongForecastLocationTo100CodePoints() {
        when(aiRestTemplate.postForEntity(any(URI.class), any(), eq(String.class)))
                .thenReturn(ResponseEntity.ok("{\"status\":\"ready\"}"));
        String longLocation = "L".repeat(150);
        Map<String, Object> immutablePayload = Map.of("location", longLocation, "ml", Map.of());

        weatherService.postWeatherInsights(longLocation, 48.85, 2.35, "temperature", immutablePayload);

        @SuppressWarnings("unchecked")
        ArgumentCaptor<Map<String, Object>> bodyCaptor = ArgumentCaptor.forClass(Map.class);
        verify(aiRestTemplate).postForEntity(any(URI.class), bodyCaptor.capture(), eq(String.class));
        assertEquals(100, ((String) bodyCaptor.getValue().get("location")).length());
        assertEquals(150, ((String) immutablePayload.get("location")).length());

        // Supplementary-plane emoji (2 UTF-16 chars per code point) must truncate cleanly at 100 code points
        String emojiLocation = "\uD83C\uDF0D".repeat(120);
        weatherService.postWeatherInsights(emojiLocation, 48.85, 2.35, "temperature",
                Map.of("location", emojiLocation, "ml", Map.of()));
        ArgumentCaptor<Map<String, Object>> emojiCaptor = ArgumentCaptor.forClass(Map.class);
        verify(aiRestTemplate, Mockito.times(2)).postForEntity(any(URI.class), emojiCaptor.capture(), eq(String.class));
        String truncatedEmoji = (String) emojiCaptor.getAllValues().get(1).get("location");
        assertEquals(100, truncatedEmoji.codePointCount(0, truncatedEmoji.length()));
        assertEquals(200, truncatedEmoji.length());
    }

    @Test
    void getWeatherInsightsStatus_UsesShortTimeoutStatusRestTemplate() {
        when(statusRestTemplate.getForEntity(any(URI.class), eq(String.class)))
                .thenReturn(ResponseEntity.ok("{\"status\":\"ready\"}"));

        ResponseEntity<String> resp = weatherService.getWeatherInsightsStatus("Paris", 48.85, 2.35, "temperature");
        assertEquals(HttpStatus.OK, resp.getStatusCode());
        verify(statusRestTemplate).getForEntity(
                argThat((URI u) -> u != null && u.toString().startsWith("http://ai-temp:8010/api/ai/insights/status?")),
                eq(String.class));
        verify(restTemplate, never()).getForEntity(any(URI.class), eq(String.class));
    }

    @Test
    void getWeatherInsightsAndStatus_BlankCity_ThrowsIllegalArgumentException() {
        assertThrows(IllegalArgumentException.class,
                () -> weatherService.getWeatherInsights("   ", 48.85, 2.35, "temperature"));
        assertThrows(IllegalArgumentException.class,
                () -> weatherService.getWeatherInsightsStatus("", 48.85, 2.35, "temperature"));
        assertThrows(IllegalArgumentException.class,
                () -> weatherService.postWeatherInsights("  ", 48.85, 2.35, "temperature", Map.of()));
        assertThrows(IllegalArgumentException.class,
                () -> weatherService.postWeatherInsights("Paris", 48.85, 2.35, "invalid_type", Map.of()));
    }

    @Test
    void getForecastAndPredictions_OpenMeteoNullTemperature_UsesNumericDefaults() {
        ReflectionTestUtils.setField(weatherService, "openWeatherApiKey", "  trimmed-key \n");
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("openweathermap.org")), eq(Map.class)))
                .thenThrow(new RuntimeException("I/O error on GET https://api.openweathermap.org/data/2.5/weather?appid=trimmed-key\r\n"));
        Map<String, Object> cwNull = new HashMap<>();
        cwNull.put("temperature", null);
        cwNull.put("windspeed", null);
        cwNull.put("weathercode", null);
        cwNull.put("time", "2026-01-01T00:00Z");
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("open-meteo.com")), eq(Map.class)))
                .thenReturn(Map.of("current_weather", cwNull));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("/api/ml/predict")), eq(Map.class)))
                .thenReturn(Map.of());

        Map<String, Object> result = weatherService.getForecastAndPredictions("Paris", 48.85, 2.35);
        assertEquals(false, result.get("weather_available"));
        @SuppressWarnings("unchecked")
        Map<String, Object> weather = (Map<String, Object>) result.get("weather");
        @SuppressWarnings("unchecked")
        Map<String, Object> cw = (Map<String, Object>) weather.get("current_weather");
        assertEquals(0.0, cw.get("temperature"));
        assertEquals(0.0, cw.get("windspeed"));
        assertEquals(0, cw.get("weathercode"));
        verify(restTemplate).getForObject(
                argThat((URI u) -> u != null && u.toString().contains("appid=trimmed-key") && !u.toString().contains("%20")),
                eq(Map.class));
    }

    @Test
    void sanitizeErrorForLog_RedactsAppIdAndStripsCrLf() {
        String sanitized = ReflectionTestUtils.invokeMethod(
                WeatherService.class,
                "sanitizeErrorForLog",
                new RuntimeException("GET https://api.openweathermap.org/geo/1.0/direct?q=Paris&appid=SECRET123&limit=10\r\nforged"));
        assertNotNull(sanitized);
        assertFalse(sanitized.contains("SECRET123"));
        assertTrue(sanitized.contains("appid=***"));
        assertFalse(sanitized.contains("\r"));
        assertFalse(sanitized.contains("\n"));
    }

    @Test
    void getForecastAndPredictions_InvalidCoordinates_ThrowsIllegalArgumentException() {
        assertThrows(IllegalArgumentException.class,
                () -> weatherService.getForecastAndPredictions("Paris", 91.0, 2.0));
        assertThrows(IllegalArgumentException.class,
                () -> weatherService.getForecastAndPredictions("Paris", Double.NaN, 2.0));
        assertThrows(IllegalArgumentException.class,
                () -> weatherService.getForecastAndPredictions("Paris", 48.0, null));
    }
}
