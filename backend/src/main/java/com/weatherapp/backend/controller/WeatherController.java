package com.weatherapp.backend.controller;

import com.weatherapp.backend.model.WeatherQuery;
import com.weatherapp.backend.service.UpstreamServiceException;
import com.weatherapp.backend.service.WeatherService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.lang.Nullable;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import javax.sql.DataSource;
import java.sql.Connection;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/weather")
public class WeatherController {

    private static final Logger log = LoggerFactory.getLogger(WeatherController.class);
    private static final int MAX_TEXT_PARAM_LENGTH = 200;
    private static final int MAX_TYPE_PARAM_LENGTH = 50;
    private static final java.util.regex.Pattern APPID_QUERY_PARAM =
            java.util.regex.Pattern.compile("(?i)(appid=)[^&\\s\"']+");
    private static final java.util.Set<String> ALLOWED_TYPES = java.util.Set.of(
            "temperature", "humidity", "precipitation", "wind_radiation");
    private final WeatherService weatherService;
    private final DataSource dataSource;

    @Autowired
    public WeatherController(WeatherService weatherService, @Nullable DataSource dataSource) {
        this.weatherService = weatherService;
        this.dataSource = dataSource;
    }

    public WeatherController(WeatherService weatherService) {
        this(weatherService, null);
    }

    private Map<String, Object> errorBody(String message, String fallback) {
        String safeFallback = (fallback != null && !fallback.isBlank()) ? fallback : "Request failed";
        String safeMessage = (message != null && !message.isBlank()) ? message : safeFallback;
        return Map.of("error", safeMessage);
    }

    private String sanitizeForLog(String value) {
        if (value == null) {
            return "null";
        }
        String sanitized = APPID_QUERY_PARAM.matcher(value).replaceAll("$1***")
                .replace('\r', ' ').replace('\n', ' ');
        return sanitized.length() > MAX_TEXT_PARAM_LENGTH
                ? sanitized.substring(0, MAX_TEXT_PARAM_LENGTH) + "..."
                : sanitized;
    }

    private void validateRequiredTextParam(String value, String fieldName) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(fieldName + " must not be blank");
        }
        if (value.length() > MAX_TEXT_PARAM_LENGTH) {
            throw new IllegalArgumentException(fieldName + " must be at most " + MAX_TEXT_PARAM_LENGTH + " characters");
        }
    }

    private void validateTypeParam(String type) {
        if (type == null || type.isBlank()) {
            return;
        }
        if (type.length() > MAX_TYPE_PARAM_LENGTH) {
            throw new IllegalArgumentException("type must be at most " + MAX_TYPE_PARAM_LENGTH + " characters");
        }
        String norm = type.toLowerCase(java.util.Locale.ROOT).replace("-", "_").trim();
        if (!ALLOWED_TYPES.contains(norm)) {
            throw new IllegalArgumentException("Invalid weather variable type: " + type);
        }
    }

    private void validateCoordinates(Double latitude, Double longitude) {
        if (latitude == null || longitude == null) {
            throw new IllegalArgumentException("Both latitude and longitude are required");
        }
        if (!Double.isFinite(latitude) || latitude < -90.0 || latitude > 90.0) {
            throw new IllegalArgumentException("Latitude must be a finite number between -90 and 90");
        }
        if (!Double.isFinite(longitude) || longitude < -180.0 || longitude > 180.0) {
            throw new IllegalArgumentException("Longitude must be a finite number between -180 and 180");
        }
    }

    @GetMapping("/health")
    public ResponseEntity<Map<String, String>> health() {
        return ResponseEntity.ok(Map.of("status", "ok"));
    }

    @GetMapping("/ready")
    public ResponseEntity<Map<String, String>> ready() {
        if (dataSource == null) {
            return ResponseEntity.status(HttpStatus.SERVICE_UNAVAILABLE)
                    .body(Map.of("status", "not_ready"));
        }
        try (Connection conn = dataSource.getConnection()) {
            if (conn != null && conn.isValid(1)) {
                return ResponseEntity.ok(Map.of("status", "ready"));
            }
        } catch (Exception e) {
            log.warn("Readiness database check failed: {}", sanitizeForLog(e.getMessage()));
        }
        return ResponseEntity.status(HttpStatus.SERVICE_UNAVAILABLE)
                .body(Map.of("status", "not_ready"));
    }

    @GetMapping("/forecast")
    public ResponseEntity<Map<String, Object>> getForecast(
            @RequestParam String city,
            @RequestParam(required = false) Double latitude,
            @RequestParam(required = false) Double longitude) {
        try {
            validateRequiredTextParam(city, "city");
            if ((latitude == null) != (longitude == null)) {
                throw new IllegalArgumentException("Both latitude and longitude must be provided together");
            }
            if (latitude != null) {
                validateCoordinates(latitude, longitude);
            }
            Map<String, Object> forecast = weatherService.getForecastAndPredictions(city, latitude, longitude);
            return ResponseEntity.ok(forecast);
        } catch (IllegalArgumentException e) {
            return ResponseEntity.badRequest().body(errorBody(e.getMessage(), "Invalid forecast request"));
        } catch (UpstreamServiceException e) {
            log.warn("Upstream failure fetching forecast for city={}: {}",
                    sanitizeForLog(city), sanitizeForLog(e.getMessage()));
            return ResponseEntity.status(e.getStatus())
                    .body(errorBody(e.getMessage(), "Upstream forecast service error"));
        } catch (Exception e) {
            log.error("Failed to fetch forecast for city={}: {} ({})",
                    sanitizeForLog(city), sanitizeForLog(e.getMessage()), e.getClass().getSimpleName());
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(errorBody(null, "Failed to fetch forecast"));
        }
    }

    @GetMapping("/chart")
    public ResponseEntity<?> getChart(
            @RequestParam Double latitude,
            @RequestParam Double longitude,
            @RequestParam(required = false, defaultValue = "temperature") String type) {
        try {
            validateCoordinates(latitude, longitude);
            validateTypeParam(type);
            byte[] chartImage = weatherService.getForecastChart(latitude, longitude, type);
            HttpHeaders headers = new HttpHeaders();
            headers.setContentType(MediaType.IMAGE_PNG);
            return new ResponseEntity<>(chartImage, headers, HttpStatus.OK);
        } catch (IllegalArgumentException e) {
            return ResponseEntity.badRequest().body(errorBody(e.getMessage(), "Invalid chart request"));
        } catch (UpstreamServiceException e) {
            log.warn("Upstream failure fetching chart ({}, {}, {}): {}",
                    latitude, longitude, sanitizeForLog(type), sanitizeForLog(e.getMessage()));
            return ResponseEntity.status(e.getStatus())
                    .body(errorBody(e.getMessage(), "Failed to fetch forecast chart"));
        } catch (Exception e) {
            log.error("Failed to fetch chart ({}, {}, {}): {} ({})",
                    latitude, longitude, sanitizeForLog(type), sanitizeForLog(e.getMessage()), e.getClass().getSimpleName());
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(errorBody(null, "Failed to fetch forecast chart"));
        }
    }

    @GetMapping("/search")
    public ResponseEntity<?> searchCities(@RequestParam String query) {
        try {
            if (query != null && query.length() > MAX_TEXT_PARAM_LENGTH) {
                throw new IllegalArgumentException("query must be at most " + MAX_TEXT_PARAM_LENGTH + " characters");
            }
            List<Map<String, Object>> suggestions = weatherService.searchCities(query);
            return ResponseEntity.ok(suggestions);
        } catch (IllegalArgumentException e) {
            return ResponseEntity.badRequest().body(errorBody(e.getMessage(), "Invalid search query"));
        } catch (Exception e) {
            log.error("City search failed for query={}: {} ({})",
                    sanitizeForLog(query), sanitizeForLog(e.getMessage()), e.getClass().getSimpleName());
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(errorBody(null, "Failed to search cities"));
        }
    }

    @GetMapping("/history")
    public ResponseEntity<?> getHistory() {
        try {
            List<WeatherQuery> history = weatherService.getQueryHistory();
            return ResponseEntity.ok(history);
        } catch (Exception e) {
            log.error("Failed to load query history: {} ({})",
                    sanitizeForLog(e.getMessage()), e.getClass().getSimpleName());
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(errorBody(null, "Failed to load query history"));
        }
    }

    @GetMapping("/insights")
    public ResponseEntity<?> getInsights(
            @RequestParam String city,
            @RequestParam Double latitude,
            @RequestParam Double longitude,
            @RequestParam String type) {
        try {
            validateRequiredTextParam(city, "city");
            validateCoordinates(latitude, longitude);
            validateTypeParam(type);
            ResponseEntity<String> aiResponse = weatherService.getWeatherInsights(city, latitude, longitude, type);
            return ResponseEntity.status(aiResponse.getStatusCode())
                    .contentType(MediaType.APPLICATION_JSON)
                    .body(aiResponse.getBody());
        } catch (IllegalArgumentException e) {
            return ResponseEntity.badRequest()
                    .body(errorBody(e.getMessage(), "Invalid insights request"));
        } catch (UpstreamServiceException e) {
            log.warn("Upstream failure fetching insights for city={}, type={}: {}",
                    sanitizeForLog(city), sanitizeForLog(type), sanitizeForLog(e.getMessage()));
            return ResponseEntity.status(e.getStatus())
                    .body(errorBody(e.getMessage(), "AI insights service error"));
        } catch (Exception e) {
            log.error("Failed to fetch insights for city={}, type={}: {} ({})",
                    sanitizeForLog(city), sanitizeForLog(type), sanitizeForLog(e.getMessage()), e.getClass().getSimpleName());
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(errorBody(null, "Failed to fetch AI insights"));
        }
    }

    @PostMapping("/insights")
    public ResponseEntity<?> postInsights(
            @RequestParam String city,
            @RequestParam Double latitude,
            @RequestParam Double longitude,
            @RequestParam String type,
            @RequestBody Map<String, Object> forecastData) {
        try {
            validateRequiredTextParam(city, "city");
            validateCoordinates(latitude, longitude);
            validateTypeParam(type);
            if (forecastData == null || forecastData.isEmpty()) {
                throw new IllegalArgumentException("forecast payload must not be empty");
            }
            ResponseEntity<String> aiResponse = weatherService.postWeatherInsights(
                    city, latitude, longitude, type, forecastData);
            return ResponseEntity.status(aiResponse.getStatusCode())
                    .contentType(MediaType.APPLICATION_JSON)
                    .body(aiResponse.getBody());
        } catch (IllegalArgumentException e) {
            return ResponseEntity.badRequest()
                    .body(errorBody(e.getMessage(), "Invalid insights request"));
        } catch (UpstreamServiceException e) {
            log.warn("Upstream failure posting insights for city={}, type={}: {}",
                    sanitizeForLog(city), sanitizeForLog(type), sanitizeForLog(e.getMessage()));
            return ResponseEntity.status(e.getStatus())
                    .body(errorBody(e.getMessage(), "AI insights service error"));
        } catch (Exception e) {
            log.error("Failed to post insights for city={}, type={}: {} ({})",
                    sanitizeForLog(city), sanitizeForLog(type), sanitizeForLog(e.getMessage()), e.getClass().getSimpleName());
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(errorBody(null, "Failed to fetch AI insights"));
        }
    }

    @GetMapping("/insights/status")
    public ResponseEntity<?> getInsightsStatus(
            @RequestParam String city,
            @RequestParam Double latitude,
            @RequestParam Double longitude,
            @RequestParam String type) {
        try {
            validateRequiredTextParam(city, "city");
            validateCoordinates(latitude, longitude);
            validateTypeParam(type);
            ResponseEntity<String> aiResponse = weatherService.getWeatherInsightsStatus(city, latitude, longitude, type);
            return ResponseEntity.status(aiResponse.getStatusCode())
                    .contentType(MediaType.APPLICATION_JSON)
                    .body(aiResponse.getBody());
        } catch (IllegalArgumentException e) {
            return ResponseEntity.badRequest()
                    .body(errorBody(e.getMessage(), "Invalid insights status request"));
        } catch (UpstreamServiceException e) {
            log.warn("Upstream failure polling insights status for city={}, type={}: {}",
                    sanitizeForLog(city), sanitizeForLog(type), sanitizeForLog(e.getMessage()));
            return ResponseEntity.status(e.getStatus())
                    .body(errorBody(e.getMessage(), "AI insights status service error"));
        } catch (Exception e) {
            log.error("Failed to poll insights status for city={}, type={}: {} ({})",
                    sanitizeForLog(city), sanitizeForLog(type), sanitizeForLog(e.getMessage()), e.getClass().getSimpleName());
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(errorBody(null, "Failed to poll AI insights status"));
        }
    }
}
