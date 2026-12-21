package com.weatherapp.backend.controller;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.weatherapp.backend.model.WeatherQuery;
import com.weatherapp.backend.service.WeatherService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/weather")
public class WeatherController {

    private static final Logger log = LoggerFactory.getLogger(WeatherController.class);

    private final WeatherService weatherService;
    private final ObjectMapper objectMapper;

    public WeatherController(WeatherService weatherService, ObjectMapper objectMapper) {
        this.weatherService = weatherService;
        this.objectMapper = objectMapper;
    }

    private String safeErrorMessage(Exception e) {
        String msg = e.getMessage();
        return (msg != null && !msg.isBlank()) ? msg : "Unexpected internal server error";
    }

    private ResponseEntity<String> jsonErrorResponse(HttpStatus status, Exception e) {
        try {
            String body = objectMapper.writeValueAsString(Map.of("error", safeErrorMessage(e)));
            return ResponseEntity.status(status)
                    .contentType(MediaType.APPLICATION_JSON)
                    .body(body);
        } catch (JsonProcessingException ex) {
            return ResponseEntity.status(status)
                    .contentType(MediaType.APPLICATION_JSON)
                    .body("{\"error\":\"Internal serialization error\"}");
        }
    }

    @GetMapping("/health")
    public ResponseEntity<Map<String, String>> health() {
        return ResponseEntity.ok(Map.of("status", "ok"));
    }

    @GetMapping("/forecast")
    public ResponseEntity<Map<String, Object>> getForecast(
            @RequestParam String city,
            @RequestParam(required = false) Double latitude,
            @RequestParam(required = false) Double longitude) {
        try {
            Map<String, Object> forecast = weatherService.getForecastAndPredictions(city, latitude, longitude);
            return ResponseEntity.ok(forecast);
        } catch (IllegalArgumentException e) {
            return ResponseEntity.status(HttpStatus.BAD_REQUEST)
                    .body(Map.of("error", safeErrorMessage(e)));
        } catch (Exception e) {
            log.error("Forecast request failed for city='{}': {}", city, e.getMessage(), e);
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                    .body(Map.of("error", safeErrorMessage(e)));
        }
    }

    @GetMapping("/chart")
    public ResponseEntity<byte[]> getChart(
            @RequestParam Double latitude,
            @RequestParam Double longitude,
            @RequestParam(required = false, defaultValue = "temperature") String type) {
        try {
            byte[] chartImage = weatherService.getForecastChart(latitude, longitude, type);
            HttpHeaders headers = new HttpHeaders();
            headers.setContentType(MediaType.IMAGE_PNG);
            return new ResponseEntity<>(chartImage, headers, HttpStatus.OK);
        } catch (IllegalArgumentException e) {
            return ResponseEntity.status(HttpStatus.BAD_REQUEST).build();
        } catch (Exception e) {
            log.error("Chart request failed for ({}, {}, {}): {}", latitude, longitude, type, e.getMessage(), e);
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR).build();
        }
    }

    @GetMapping("/search")
    public ResponseEntity<List<Map<String, Object>>> searchCities(@RequestParam String query) {
        try {
            List<Map<String, Object>> suggestions = weatherService.searchCities(query);
            return ResponseEntity.ok(suggestions);
        } catch (Exception e) {
            log.error("City search failed for query='{}': {}", query, e.getMessage(), e);
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR).body(List.of());
        }
    }

    @GetMapping("/history")
    public ResponseEntity<List<WeatherQuery>> getHistory() {
        try {
            List<WeatherQuery> history = weatherService.getQueryHistory();
            return ResponseEntity.ok(history);
        } catch (Exception e) {
            log.error("Query history fetch failed: {}", e.getMessage(), e);
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR).body(List.of());
        }
    }

    @GetMapping("/insights")
    public ResponseEntity<String> getInsights(
            @RequestParam String city,
            @RequestParam Double latitude,
            @RequestParam Double longitude,
            @RequestParam String type) {
        return handleInsightsRequest(city, latitude, longitude, type, null);
    }

    @PostMapping("/insights")
    public ResponseEntity<String> postInsights(
            @RequestParam String city,
            @RequestParam Double latitude,
            @RequestParam Double longitude,
            @RequestParam String type,
            @RequestBody(required = false) Map<String, Object> forecast) {
        return handleInsightsRequest(city, latitude, longitude, type, forecast);
    }

    private ResponseEntity<String> handleInsightsRequest(
            String city,
            Double latitude,
            Double longitude,
            String type,
            Map<String, Object> forecast) {
        try {
            ResponseEntity<String> upstream = weatherService.getWeatherInsights(
                    city, latitude, longitude, type, forecast);
            return ResponseEntity.status(upstream.getStatusCode())
                    .contentType(MediaType.APPLICATION_JSON)
                    .body(upstream.getBody());
        } catch (IllegalArgumentException e) {
            return jsonErrorResponse(HttpStatus.BAD_REQUEST, e);
        } catch (Exception e) {
            log.error("Insights request failed for city='{}', type='{}': {}", city, type, e.getMessage(), e);
            return jsonErrorResponse(HttpStatus.INTERNAL_SERVER_ERROR, e);
        }
    }

    @GetMapping("/insights/status")
    public ResponseEntity<String> getInsightsStatus(
            @RequestParam String city,
            @RequestParam Double latitude,
            @RequestParam Double longitude,
            @RequestParam String type) {
        try {
            ResponseEntity<String> upstream = weatherService.getWeatherInsightsStatus(
                    city, latitude, longitude, type);
            return ResponseEntity.status(upstream.getStatusCode())
                    .contentType(MediaType.APPLICATION_JSON)
                    .body(upstream.getBody());
        } catch (IllegalArgumentException e) {
            return jsonErrorResponse(HttpStatus.BAD_REQUEST, e);
        } catch (Exception e) {
            log.error("Insights status poll failed for city='{}', type='{}': {}", city, type, e.getMessage(), e);
            return jsonErrorResponse(HttpStatus.INTERNAL_SERVER_ERROR, e);
        }
    }
}
