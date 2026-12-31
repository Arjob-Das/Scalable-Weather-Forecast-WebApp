package com.weatherapp.backend.controller;

import com.weatherapp.backend.service.UpstreamServiceException;
import com.weatherapp.backend.service.WeatherService;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.Mockito;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;

import javax.sql.DataSource;
import java.sql.Connection;
import java.sql.SQLException;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.anyDouble;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class WeatherControllerTest {

    private WeatherService weatherService;
    private WeatherController controller;

    @BeforeEach
    void setUp() {
        weatherService = Mockito.mock(WeatherService.class);
        controller = new WeatherController(weatherService);
    }

    @Test
    void health_ReturnsOk() {
        ResponseEntity<Map<String, String>> resp = controller.health();
        assertEquals(HttpStatus.OK, resp.getStatusCode());
        assertEquals(Map.of("status", "ok"), resp.getBody());
    }

    @Test
    void ready_WithoutDataSource_ReturnsServiceUnavailable() {
        ResponseEntity<Map<String, String>> resp = controller.ready();
        assertEquals(HttpStatus.SERVICE_UNAVAILABLE, resp.getStatusCode());
        assertEquals(Map.of("status", "not_ready"), resp.getBody());
    }

    @Test
    void ready_ValidConnection_ReturnsReady() throws Exception {
        DataSource dataSource = Mockito.mock(DataSource.class);
        Connection connection = Mockito.mock(Connection.class);
        when(dataSource.getConnection()).thenReturn(connection);
        when(connection.isValid(1)).thenReturn(true);

        WeatherController readyController = new WeatherController(weatherService, dataSource);
        ResponseEntity<Map<String, String>> resp = readyController.ready();

        assertEquals(HttpStatus.OK, resp.getStatusCode());
        assertEquals(Map.of("status", "ready"), resp.getBody());
        verify(connection).isValid(1);
        verify(connection).close();
    }

    @Test
    void ready_InvalidConnectionOrSqlException_ReturnsServiceUnavailable() throws Exception {
        DataSource invalidDs = Mockito.mock(DataSource.class);
        Connection invalidConn = Mockito.mock(Connection.class);
        when(invalidDs.getConnection()).thenReturn(invalidConn);
        when(invalidConn.isValid(1)).thenReturn(false);

        WeatherController invalidController = new WeatherController(weatherService, invalidDs);
        ResponseEntity<Map<String, String>> invalidResp = invalidController.ready();
        assertEquals(HttpStatus.SERVICE_UNAVAILABLE, invalidResp.getStatusCode());
        assertEquals(Map.of("status", "not_ready"), invalidResp.getBody());
        verify(invalidConn).isValid(1);
        verify(invalidConn).close();

        DataSource failingDs = Mockito.mock(DataSource.class);
        when(failingDs.getConnection()).thenThrow(new SQLException("Connection refused"));
        WeatherController failingController = new WeatherController(weatherService, failingDs);
        ResponseEntity<Map<String, String>> failingResp = failingController.ready();
        assertEquals(HttpStatus.SERVICE_UNAVAILABLE, failingResp.getStatusCode());
        assertEquals(Map.of("status", "not_ready"), failingResp.getBody());
    }

    @Test
    void getForecast_InvalidInputs_ReturnsBadRequest() {
        assertEquals(HttpStatus.BAD_REQUEST, controller.getForecast("   ", 10.0, 20.0).getStatusCode());
        assertEquals(HttpStatus.BAD_REQUEST, controller.getForecast("Paris", 48.0, null).getStatusCode());
        assertEquals(HttpStatus.BAD_REQUEST, controller.getForecast("Paris", null, 2.0).getStatusCode());
        assertEquals(HttpStatus.BAD_REQUEST, controller.getForecast("Paris", 95.0, 2.0).getStatusCode());
        assertEquals(HttpStatus.BAD_REQUEST, controller.getForecast("Paris", 48.0, 185.0).getStatusCode());
        assertEquals(HttpStatus.BAD_REQUEST, controller.getForecast("Paris", Double.NaN, 2.0).getStatusCode());
        assertEquals(HttpStatus.BAD_REQUEST, controller.getForecast("Paris", 48.0, Double.POSITIVE_INFINITY).getStatusCode());
        assertEquals(HttpStatus.BAD_REQUEST, controller.getForecast("A".repeat(201), null, null).getStatusCode());
    }

    @Test
    void typeParamTooLong_ReturnsBadRequestAcrossEndpoints() {
        String longType = "t".repeat(51);
        assertEquals(HttpStatus.BAD_REQUEST, controller.getChart(48.85, 2.35, longType).getStatusCode());
        assertEquals(HttpStatus.BAD_REQUEST, controller.getInsights("Paris", 48.85, 2.35, longType).getStatusCode());
        assertEquals(HttpStatus.BAD_REQUEST, controller.getInsightsStatus("Paris", 48.85, 2.35, longType).getStatusCode());
    }

    @Test
    void searchCities_TooLongQuery_ReturnsBadRequest() {
        assertEquals(HttpStatus.BAD_REQUEST, controller.searchCities("q".repeat(201)).getStatusCode());
    }

    @Test
    void nullExceptionMessages_UseFallbackWithoutNullPointerException() {
        when(weatherService.getForecastAndPredictions("Paris", null, null))
                .thenThrow(new IllegalArgumentException((String) null));
        ResponseEntity<Map<String, Object>> badReq = controller.getForecast("Paris", null, null);
        assertEquals(HttpStatus.BAD_REQUEST, badReq.getStatusCode());
        assertEquals("Invalid forecast request", badReq.getBody().get("error"));

        when(weatherService.getForecastChart(48.85, 2.35, "temperature"))
                .thenThrow(new UpstreamServiceException(HttpStatus.BAD_GATEWAY, null));
        ResponseEntity<?> chartResp = controller.getChart(48.85, 2.35, "temperature");
        assertEquals(HttpStatus.BAD_GATEWAY, chartResp.getStatusCode());
        assertEquals(Map.of("error", "Failed to fetch forecast chart"), chartResp.getBody());

        when(weatherService.getWeatherInsights("Paris", 48.85, 2.35, "temperature"))
                .thenThrow(new UpstreamServiceException(HttpStatus.BAD_GATEWAY, null));
        ResponseEntity<?> insightsResp = controller.getInsights("Paris", 48.85, 2.35, "temperature");
        assertEquals(HttpStatus.BAD_GATEWAY, insightsResp.getStatusCode());
        assertEquals(Map.of("error", "AI insights service error"), insightsResp.getBody());
    }

    @Test
    void getForecast_CityNotFound_ReturnsNotFound() {
        when(weatherService.getForecastAndPredictions("Atlantis", null, null))
                .thenThrow(new UpstreamServiceException(HttpStatus.NOT_FOUND, "City not found"));

        ResponseEntity<Map<String, Object>> resp = controller.getForecast("Atlantis", null, null);
        assertEquals(HttpStatus.NOT_FOUND, resp.getStatusCode());
        assertEquals("City not found", resp.getBody().get("error"));
    }

    @Test
    void getForecast_UnexpectedException_DoesNotLeakRawMessage() {
        when(weatherService.getForecastAndPredictions("Paris", null, null))
                .thenThrow(new RuntimeException("INTERNAL_SECRET_DB_PASSWORD_LEAK"));

        ResponseEntity<Map<String, Object>> resp = controller.getForecast("Paris", null, null);
        assertEquals(HttpStatus.INTERNAL_SERVER_ERROR, resp.getStatusCode());
        assertEquals("Failed to fetch forecast", resp.getBody().get("error"));
    }

    @Test
    void getInsights_UpstreamUnavailable_Returns503() {
        when(weatherService.getWeatherInsights(anyString(), anyDouble(), anyDouble(), anyString()))
                .thenThrow(new UpstreamServiceException(
                        HttpStatus.SERVICE_UNAVAILABLE, "ML prediction service is currently unavailable"));

        ResponseEntity<?> resp = controller.getInsights("Paris", 48.85, 2.35, "temperature");
        assertEquals(HttpStatus.SERVICE_UNAVAILABLE, resp.getStatusCode());
        assertEquals(Map.of("error", "ML prediction service is currently unavailable"), resp.getBody());
    }

    @Test
    void getInsights_UnexpectedException_DoesNotLeakRawMessage() {
        when(weatherService.getWeatherInsights(anyString(), anyDouble(), anyDouble(), anyString()))
                .thenThrow(new RuntimeException("secret-stack-detail"));

        ResponseEntity<?> resp = controller.getInsights("Paris", 48.85, 2.35, "temperature");
        assertEquals(HttpStatus.INTERNAL_SERVER_ERROR, resp.getStatusCode());
        assertEquals(Map.of("error", "Failed to fetch AI insights"), resp.getBody());
    }

    @Test
    void postInsights_CompatibilityShim_DelegatesToService() {
        Map<String, Object> body = Map.of("location", "Paris", "ml", Map.of());
        when(weatherService.postWeatherInsights("Paris", 48.85, 2.35, "wind-radiation", body))
                .thenReturn(ResponseEntity.ok("{\"status\":\"ready\"}"));

        ResponseEntity<?> resp = controller.postInsights("Paris", 48.85, 2.35, "wind-radiation", body);
        assertEquals(HttpStatus.OK, resp.getStatusCode());
        assertEquals("{\"status\":\"ready\"}", resp.getBody());
    }

    @Test
    void postInsights_EmptyBody_ReturnsBadRequest() {
        ResponseEntity<?> resp = controller.postInsights("Paris", 48.85, 2.35, "temperature", Map.of());
        assertEquals(HttpStatus.BAD_REQUEST, resp.getStatusCode());
    }

    @Test
    void postInsights_InvalidType_ReturnsBadRequest() {
        ResponseEntity<?> resp = controller.postInsights("Paris", 48.85, 2.35, "invalid_type", Map.of("a", 1));
        assertEquals(HttpStatus.BAD_REQUEST, resp.getStatusCode());
    }
}
