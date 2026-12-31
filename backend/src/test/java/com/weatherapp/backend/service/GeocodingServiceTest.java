package com.weatherapp.backend.service;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.mockito.Mockito;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.test.util.ReflectionTestUtils;
import org.springframework.web.client.RestTemplate;

import java.net.URI;
import java.util.*;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class GeocodingServiceTest {

    private GeocodingService geocodingService;
    private RestTemplate restTemplate;

    @BeforeEach
    void setUp() {
        geocodingService = new GeocodingService();
        restTemplate = Mockito.mock(RestTemplate.class);
        ReflectionTestUtils.setField(geocodingService, "restTemplate", restTemplate);
        ReflectionTestUtils.setField(geocodingService, "openWeatherApiKey", "test-key");
    }

    @Test
    void geocodeCity_BlankOrPunctuationOnlyName_ThrowsIllegalArgumentException() {
        assertThrows(IllegalArgumentException.class, () -> geocodingService.geocodeCity(""));
        assertThrows(IllegalArgumentException.class, () -> geocodingService.geocodeCity("   "));
        assertThrows(IllegalArgumentException.class, () -> geocodingService.geocodeCity(null));
        assertThrows(IllegalArgumentException.class, () -> geocodingService.geocodeCity("!!!"));
        assertThrows(IllegalArgumentException.class, () -> geocodingService.geocodeCity(",,,"));
    }

    @Test
    void geocodeCity_NoMatch_ThrowsNotFoundUpstreamServiceException() {
        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenReturn(new ResponseEntity<>(List.of(), HttpStatus.OK));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("geocoding-api.open-meteo.com")), eq(Map.class)))
                .thenReturn(Map.of());

        UpstreamServiceException ex = assertThrows(UpstreamServiceException.class,
                () -> geocodingService.geocodeCity("Atlantis"));
        assertEquals(HttpStatus.NOT_FOUND, ex.getStatus());
        assertEquals("City not found", ex.getMessage());
    }

    @Test
    void geocodeCity_SuccessOpenWeather_NoDoubleEncoding() {
        Map<String, Object> mockResult = new HashMap<>();
        mockResult.put("lat", 40.7128);
        mockResult.put("lon", -74.0060);
        mockResult.put("name", "New York");
        mockResult.put("state", "New York");
        mockResult.put("country", "US");

        List<Map<String, Object>> mockBody = List.of(mockResult);
        ResponseEntity<List> mockResponse = new ResponseEntity<>(mockBody, HttpStatus.OK);

        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenReturn(mockResponse);

        Map<String, Object> result = geocodingService.geocodeCity("New York");

        ArgumentCaptor<URI> uriCaptor = ArgumentCaptor.forClass(URI.class);
        verify(restTemplate).getForEntity(uriCaptor.capture(), eq(List.class));
        assertTrue(uriCaptor.getValue().toString().contains("q=New%20York"));
        assertFalse(uriCaptor.getValue().toString().contains("%25"));

        assertNotNull(result);
        assertEquals(40.7128, result.get("latitude"));
        assertEquals(-74.0060, result.get("longitude"));
        assertEquals("New York", result.get("name"));
        assertEquals("New York", result.get("admin1"));
        assertEquals("US", result.get("country"));
    }

    @Test
    void geocodeCity_EncodesPlusAndBracesSafely() {
        Map<String, Object> mockResult = new HashMap<>();
        mockResult.put("lat", 10.0);
        mockResult.put("lon", 20.0);
        mockResult.put("name", "A+B {test}");
        mockResult.put("country", "US");

        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenReturn(new ResponseEntity<>(List.of(mockResult), HttpStatus.OK));

        geocodingService.geocodeCity("A+B {test}");

        ArgumentCaptor<URI> uriCaptor = ArgumentCaptor.forClass(URI.class);
        verify(restTemplate).getForEntity(uriCaptor.capture(), eq(List.class));
        assertTrue(uriCaptor.getValue().toString().contains("q=A%2BB%20%7Btest%7D"));
    }

    @Test
    void geocodeCity_FallbackOpenMeteo() {
        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenThrow(new RuntimeException("API error"));

        Map<String, Object> mockMeteoResult = new HashMap<>();
        mockMeteoResult.put("latitude", 48.8566);
        mockMeteoResult.put("longitude", 2.3522);
        mockMeteoResult.put("name", "Paris");
        mockMeteoResult.put("admin1", "Ile-de-France");
        mockMeteoResult.put("country", "France");
        mockMeteoResult.put("country_code", "FR");

        Map<String, Object> mockBody = new HashMap<>();
        mockBody.put("results", List.of(mockMeteoResult));

        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("geocoding-api.open-meteo.com")), eq(Map.class)))
                .thenReturn(mockBody);

        Map<String, Object> result = geocodingService.geocodeCity("Paris");

        assertNotNull(result);
        assertEquals(48.8566, result.get("latitude"));
        assertEquals(2.3522, result.get("longitude"));
        assertEquals("Paris", result.get("name"));
        assertEquals("Ile-de-France", result.get("admin1"));
        assertEquals("France", result.get("country"));
    }

    @Test
    void searchCities_EmptyQuery_ReturnsEmptyList() {
        List<Map<String, Object>> results = geocodingService.searchCities("");
        assertTrue(results.isEmpty());

        results = geocodingService.searchCities("a");
        assertTrue(results.isEmpty());

        results = geocodingService.searchCities("!!!");
        assertTrue(results.isEmpty());
    }

    @Test
    void searchCities_SuccessOpenWeather() {
        Map<String, Object> mockResult = new HashMap<>();
        mockResult.put("lat", 34.0522);
        mockResult.put("lon", -118.2437);
        mockResult.put("name", "Los Angeles");
        mockResult.put("country", "US");
        mockResult.put("state", "California");

        List<Map<String, Object>> mockBody = List.of(mockResult);
        ResponseEntity<List> mockResponse = new ResponseEntity<>(mockBody, HttpStatus.OK);

        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenReturn(mockResponse);

        List<Map<String, Object>> results = geocodingService.searchCities("Los Angeles");

        assertNotNull(results);
        assertFalse(results.isEmpty());
        Map<String, Object> firstSug = results.get(0);
        assertEquals("Los Angeles", firstSug.get("name"));
        assertEquals("California", firstSug.get("admin1"));
        assertEquals(34.0522, firstSug.get("latitude"));
    }

    @Test
    void geocodeCity_MultiTokenPrefersRegexMatchOverExactMatch_OpenWeather() {
        Map<String, Object> parisFrance = new HashMap<>();
        parisFrance.put("lat", 48.8566);
        parisFrance.put("lon", 2.3522);
        parisFrance.put("name", "Paris");
        parisFrance.put("country", "FR");

        Map<String, Object> parisTexas = new HashMap<>();
        parisTexas.put("lat", 33.6609);
        parisTexas.put("lon", -95.5555);
        parisTexas.put("name", "Paris");
        parisTexas.put("state", "Texas");
        parisTexas.put("country", "US");

        ResponseEntity<List> mockResponse = new ResponseEntity<>(List.of(parisFrance, parisTexas), HttpStatus.OK);
        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenReturn(mockResponse);

        Map<String, Object> result = geocodingService.geocodeCity("Paris, Texas");

        assertNotNull(result);
        assertEquals(33.6609, result.get("latitude"));
        assertEquals(-95.5555, result.get("longitude"));
        assertEquals("Texas", result.get("admin1"));
        assertEquals("US", result.get("country"));
    }

    @Test
    void geocodeCity_MultiTokenPrefersRegexMatchOverExactMatch_OpenMeteo() {
        ReflectionTestUtils.setField(geocodingService, "openWeatherApiKey", "");

        Map<String, Object> parisFrance = new HashMap<>();
        parisFrance.put("latitude", 48.8566);
        parisFrance.put("longitude", 2.3522);
        parisFrance.put("name", "Paris");
        parisFrance.put("admin1", "Ile-de-France");
        parisFrance.put("country", "France");

        Map<String, Object> parisTexas = new HashMap<>();
        parisTexas.put("latitude", 33.6609);
        parisTexas.put("longitude", -95.5555);
        parisTexas.put("name", "Paris");
        parisTexas.put("admin1", "Texas");
        parisTexas.put("country", "United States");

        Map<String, Object> mockBody = new HashMap<>();
        mockBody.put("results", List.of(parisFrance, parisTexas));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("geocoding-api.open-meteo.com")), eq(Map.class)))
                .thenReturn(mockBody);

        Map<String, Object> result = geocodingService.geocodeCity("Paris, Texas");

        assertNotNull(result);
        assertEquals(33.6609, result.get("latitude"));
        assertEquals(-95.5555, result.get("longitude"));
        assertEquals("United States", result.get("country"));
    }

    @Test
    void geocodeCity_MultiWordExactMatchPrefersExactOverPrefix() {
        Map<String, Object> newYorkMills = new HashMap<>();
        newYorkMills.put("lat", 43.1045);
        newYorkMills.put("lon", -75.2913);
        newYorkMills.put("name", "New York Mills");
        newYorkMills.put("state", "New York");
        newYorkMills.put("country", "US");

        Map<String, Object> newYork = new HashMap<>();
        newYork.put("lat", 40.7128);
        newYork.put("lon", -74.0060);
        newYork.put("name", "New York");
        newYork.put("state", "New York");
        newYork.put("country", "US");

        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenReturn(new ResponseEntity<>(List.of(newYorkMills, newYork), HttpStatus.OK));

        Map<String, Object> result = geocodingService.geocodeCity("New York");
        assertEquals("New York", result.get("name"));
        assertEquals(40.7128, result.get("latitude"));
    }

    @Test
    void geocodeCity_MatchesIsoCountryCodesInOpenWeatherAndOpenMeteo() {
        Map<String, Object> parisRussia = new HashMap<>();
        parisRussia.put("lat", 53.2975);
        parisRussia.put("lon", 60.1003);
        parisRussia.put("name", "Paris");
        parisRussia.put("country", "RU");

        Map<String, Object> parisUs = new HashMap<>();
        parisUs.put("lat", 33.6609);
        parisUs.put("lon", -95.5555);
        parisUs.put("name", "Paris");
        parisUs.put("state", "Texas");
        parisUs.put("country", "US");

        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenReturn(new ResponseEntity<>(List.of(parisRussia, parisUs), HttpStatus.OK));

        Map<String, Object> owResult = geocodingService.geocodeCity("Paris, US");
        assertEquals("US", owResult.get("country"));
        assertEquals(33.6609, owResult.get("latitude"));

        ReflectionTestUtils.setField(geocodingService, "openWeatherApiKey", "");
        Map<String, Object> berlinUs = new HashMap<>();
        berlinUs.put("latitude", 44.4687);
        berlinUs.put("longitude", -71.1851);
        berlinUs.put("name", "Berlin");
        berlinUs.put("admin1", "Rhode Island");
        berlinUs.put("country", "United States");
        berlinUs.put("country_code", "US");

        Map<String, Object> berlinDe = new HashMap<>();
        berlinDe.put("latitude", 52.5244);
        berlinDe.put("longitude", 13.4105);
        berlinDe.put("name", "Berlin");
        berlinDe.put("admin1", "Berlin");
        berlinDe.put("country", "Germany");
        berlinDe.put("country_code", "DE");

        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("geocoding-api.open-meteo.com")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of(berlinUs, berlinDe)));

        Map<String, Object> omResult = geocodingService.geocodeCity("Berlin, DE");
        assertEquals("Germany", omResult.get("country"));
        assertEquals(52.5244, omResult.get("latitude"));

        Map<String, Object> tokyoJp = new HashMap<>();
        tokyoJp.put("latitude", 35.6895);
        tokyoJp.put("longitude", 139.6917);
        tokyoJp.put("name", "Tokyo");
        tokyoJp.put("admin1", "Tokyo");
        tokyoJp.put("country", "Japan");
        tokyoJp.put("country_code", "JP");

        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("name=Tokyo")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of(tokyoJp)));

        Map<String, Object> jpResult = geocodingService.geocodeCity("Tokyo, JP");
        assertEquals("Tokyo", jpResult.get("name"));
        assertEquals("Japan", jpResult.get("country"));
    }

    @Test
    void geocodeCity_HandlesApostrophesPunctuationAndLeadingComma() {
        ReflectionTestUtils.setField(geocodingService, "openWeatherApiKey", "");

        Map<String, Object> xian = new HashMap<>();
        xian.put("latitude", 34.3416);
        xian.put("longitude", 108.9398);
        xian.put("name", "Xi'an");
        xian.put("admin1", "Shaanxi");
        xian.put("country", "China");
        xian.put("country_code", "CN");

        Map<String, Object> stJohns = new HashMap<>();
        stJohns.put("latitude", 47.5615);
        stJohns.put("longitude", -52.7126);
        stJohns.put("name", "St. John's");
        stJohns.put("admin1", "Newfoundland and Labrador");
        stJohns.put("country", "Canada");
        stJohns.put("country_code", "CA");

        Map<String, Object> paris = new HashMap<>();
        paris.put("latitude", 48.8566);
        paris.put("longitude", 2.3522);
        paris.put("name", "Paris");
        paris.put("admin1", "Ile-de-France");
        paris.put("country", "France");
        paris.put("country_code", "FR");

        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("name=Xi")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of(xian)));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("name=St")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of(stJohns)));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("name=Paris")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of(paris)));

        assertEquals("Xi'an", geocodingService.geocodeCity("Xi'an").get("name"));
        assertEquals("St. John's", geocodingService.geocodeCity("St. John's").get("name"));
        assertEquals("Paris", geocodingService.geocodeCity(", Paris").get("name"));
    }

    @Test
    void geocodeCity_SkipsBlankNameRecords() {
        Map<String, Object> blankName = new HashMap<>();
        blankName.put("lat", 1.0);
        blankName.put("lon", 2.0);
        blankName.put("name", "   ");
        blankName.put("country", "US");

        Map<String, Object> valid = new HashMap<>();
        valid.put("lat", 48.8566);
        valid.put("lon", 2.3522);
        valid.put("name", "Paris");
        valid.put("country", "FR");

        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenReturn(new ResponseEntity<>(List.of(blankName, valid), HttpStatus.OK));

        Map<String, Object> result = geocodingService.geocodeCity("Paris");
        assertEquals("Paris", result.get("name"));
        assertEquals(48.8566, result.get("latitude"));
    }

    @Test
    void searchCities_ExtractsCityTermBeforeCommaAndMatchesCountryCode() {
        Map<String, Object> parisUs = new HashMap<>();
        parisUs.put("lat", 33.6609);
        parisUs.put("lon", -95.5555);
        parisUs.put("name", "Paris");
        parisUs.put("state", "Texas");
        parisUs.put("country", "US");

        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenReturn(new ResponseEntity<>(List.of(parisUs), HttpStatus.OK));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("geocoding-api.open-meteo.com")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of()));

        List<Map<String, Object>> results = geocodingService.searchCities("Paris, US");

        ArgumentCaptor<URI> owCaptor = ArgumentCaptor.forClass(URI.class);
        verify(restTemplate).getForEntity(owCaptor.capture(), eq(List.class));
        assertTrue(owCaptor.getValue().toString().contains("q=Paris&"));

        ArgumentCaptor<URI> omCaptor = ArgumentCaptor.forClass(URI.class);
        verify(restTemplate).getForObject(omCaptor.capture(), eq(Map.class));
        assertTrue(omCaptor.getValue().toString().contains("name=Paris&"));

        assertEquals(1, results.size());
        assertEquals("Paris", results.get(0).get("name"));
        assertEquals("Texas", results.get(0).get("admin1"));

        ReflectionTestUtils.setField(geocodingService, "openWeatherApiKey", "");
        Map<String, Object> parisFrOm = new HashMap<>();
        parisFrOm.put("id", 2988507);
        parisFrOm.put("name", "Paris");
        parisFrOm.put("admin1", "Ile-de-France");
        parisFrOm.put("country", "France");
        parisFrOm.put("country_code", "FR");
        parisFrOm.put("latitude", 48.8566);
        parisFrOm.put("longitude", 2.3522);
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("name=Paris")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of(parisFrOm)));

        List<Map<String, Object>> leadingCommaResults = geocodingService.searchCities(", Paris");
        assertEquals(1, leadingCommaResults.size());
        assertEquals("Paris", leadingCommaResults.get(0).get("name"));
    }

    @Test
    void searchCities_DeduplicatesByAntimeridianSafeCoordsKeepingDistinctSameNameCities() {
        Map<String, Object> springfieldIlOw = new HashMap<>();
        springfieldIlOw.put("lat", 39.7817);
        springfieldIlOw.put("lon", -89.6501);
        springfieldIlOw.put("name", "Springfield");
        springfieldIlOw.put("state", "Illinois");
        springfieldIlOw.put("country", "US");

        Map<String, Object> blankNameOm = new HashMap<>();
        blankNameOm.put("id", 1);
        blankNameOm.put("name", "  ");
        blankNameOm.put("latitude", 39.0);
        blankNameOm.put("longitude", -89.0);
        blankNameOm.put("country", "United States");

        Map<String, Object> springfieldIlDupOm = new HashMap<>();
        springfieldIlDupOm.put("id", 2);
        springfieldIlDupOm.put("name", "Springfield");
        springfieldIlDupOm.put("admin1", "Illinois");
        springfieldIlDupOm.put("country", "United States");
        springfieldIlDupOm.put("country_code", "US");
        springfieldIlDupOm.put("latitude", 39.7800);
        springfieldIlDupOm.put("longitude", -89.6500);

        Map<String, Object> springfieldMoOm = new HashMap<>();
        springfieldMoOm.put("id", 3);
        springfieldMoOm.put("name", "Springfield");
        springfieldMoOm.put("admin1", "Missouri");
        springfieldMoOm.put("country", "United States");
        springfieldMoOm.put("country_code", "US");
        springfieldMoOm.put("latitude", 37.2090);
        springfieldMoOm.put("longitude", -93.2923);

        Map<String, Object> springfieldMoDupOm = new HashMap<>();
        springfieldMoDupOm.put("id", 4);
        springfieldMoDupOm.put("name", "Springfield");
        springfieldMoDupOm.put("admin1", "Missouri");
        springfieldMoDupOm.put("country", "United States");
        springfieldMoDupOm.put("country_code", "US");
        springfieldMoDupOm.put("latitude", 37.2100);
        springfieldMoDupOm.put("longitude", -93.2900);

        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenReturn(new ResponseEntity<>(List.of(springfieldIlOw), HttpStatus.OK));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("geocoding-api.open-meteo.com")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of(blankNameOm, springfieldIlDupOm, springfieldMoOm, springfieldMoDupOm)));

        List<Map<String, Object>> results = geocodingService.searchCities("Springfield");

        assertEquals(2, results.size());
        assertEquals("Illinois", results.get(0).get("admin1"));
        assertEquals("Missouri", results.get(1).get("admin1"));
    }

    @Test
    void searchCities_DeduplicatesAcrossAntimeridianAndOrdersMultiWordExactFirst() {
        ReflectionTestUtils.setField(geocodingService, "openWeatherApiKey", "");

        Map<String, Object> east = new HashMap<>();
        east.put("id", 10);
        east.put("name", "Taveuni");
        east.put("country", "Fiji");
        east.put("country_code", "FJ");
        east.put("latitude", -16.82);
        east.put("longitude", 179.98);

        Map<String, Object> west = new HashMap<>();
        west.put("id", 11);
        west.put("name", "Taveuni");
        west.put("country", "Fiji");
        west.put("country_code", "FJ");
        west.put("latitude", -16.82);
        west.put("longitude", -179.99);

        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("name=Taveuni")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of(east, west)));

        List<Map<String, Object>> fijiResults = geocodingService.searchCities("Taveuni");
        assertEquals(1, fijiResults.size());

        Map<String, Object> nyMills = new HashMap<>();
        nyMills.put("id", 20);
        nyMills.put("name", "New York Mills");
        nyMills.put("admin1", "New York");
        nyMills.put("country", "United States");
        nyMills.put("latitude", 43.1045);
        nyMills.put("longitude", -75.2913);

        Map<String, Object> ny = new HashMap<>();
        ny.put("id", 21);
        ny.put("name", "New York");
        ny.put("admin1", "New York");
        ny.put("country", "United States");
        ny.put("latitude", 40.7128);
        ny.put("longitude", -74.0060);

        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("name=New%20York")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of(nyMills, ny)));

        List<Map<String, Object>> nyResults = geocodingService.searchCities("New York");
        assertEquals(2, nyResults.size());
        assertEquals("New York", nyResults.get(0).get("name"));
        assertEquals("New York Mills", nyResults.get(1).get("name"));
    }

    @Test
    void searchCities_OpenMeteo_SkipsNullAndMalformedEntries() {
        ReflectionTestUtils.setField(geocodingService, "openWeatherApiKey", "");

        Map<String, Object> missingCoords = new HashMap<>();
        missingCoords.put("name", "Paris");
        missingCoords.put("country", "Nowhere");

        Map<String, Object> validEntry = new HashMap<>();
        validEntry.put("id", 2988507);
        validEntry.put("name", "Paris");
        validEntry.put("admin1", "Ile-de-France");
        validEntry.put("country", "France");
        validEntry.put("latitude", 48.8566);
        validEntry.put("longitude", 2.3522);

        List<Object> resultsList = new ArrayList<>();
        resultsList.add(null);
        resultsList.add(missingCoords);
        resultsList.add(validEntry);

        Map<String, Object> mockBody = new HashMap<>();
        mockBody.put("results", resultsList);

        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("geocoding-api.open-meteo.com")), eq(Map.class)))
                .thenReturn(mockBody);

        List<Map<String, Object>> results = geocodingService.searchCities("Paris");

        assertEquals(1, results.size());
        assertEquals("Paris", results.get(0).get("name"));
        assertEquals(48.8566, results.get(0).get("latitude"));
    }

    @Test
    void geocodeCity_ExactAndRegexPrefersExactMatchOverSubstring_OpenWeather() {
        Map<String, Object> newYork = new HashMap<>();
        newYork.put("lat", 40.7128);
        newYork.put("lon", -74.0060);
        newYork.put("name", "New York");
        newYork.put("state", "New York");
        newYork.put("country", "US");

        Map<String, Object> york = new HashMap<>();
        york.put("lat", 53.9591);
        york.put("lon", -1.0815);
        york.put("name", "York");
        york.put("state", "England");
        york.put("country", "GB");

        ResponseEntity<List> mockResponse = new ResponseEntity<>(List.of(newYork, york), HttpStatus.OK);
        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenReturn(mockResponse);

        Map<String, Object> result = geocodingService.geocodeCity("York");

        assertNotNull(result);
        assertEquals("York", result.get("name"));
        assertEquals("GB", result.get("country"));
        assertEquals(53.9591, result.get("latitude"));
    }

    @Test
    void geocodeCity_BerlinDe_SelectsGermanyOverDelaware() {
        Map<String, Object> berlinDelawareOw = new HashMap<>();
        berlinDelawareOw.put("lat", 38.3226);
        berlinDelawareOw.put("lon", -75.2177);
        berlinDelawareOw.put("name", "Berlin");
        berlinDelawareOw.put("state", "Delaware");
        berlinDelawareOw.put("country", "US");

        Map<String, Object> berlinGermanyOw = new HashMap<>();
        berlinGermanyOw.put("lat", 52.5244);
        berlinGermanyOw.put("lon", 13.4105);
        berlinGermanyOw.put("name", "Berlin");
        berlinGermanyOw.put("state", "Berlin");
        berlinGermanyOw.put("country", "DE");

        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenReturn(new ResponseEntity<>(List.of(berlinDelawareOw, berlinGermanyOw), HttpStatus.OK));

        Map<String, Object> owResult = geocodingService.geocodeCity("Berlin, DE");
        assertNotNull(owResult);
        assertEquals("Berlin", owResult.get("name"));
        assertEquals("DE", owResult.get("country"));
        assertEquals(52.5244, owResult.get("latitude"));

        ReflectionTestUtils.setField(geocodingService, "openWeatherApiKey", "");

        Map<String, Object> berlinDelawareOm = new HashMap<>();
        berlinDelawareOm.put("latitude", 38.3226);
        berlinDelawareOm.put("longitude", -75.2177);
        berlinDelawareOm.put("name", "Berlin");
        berlinDelawareOm.put("admin1", "Delaware");
        berlinDelawareOm.put("country", "United States");
        berlinDelawareOm.put("country_code", "US");

        Map<String, Object> berlinGermanyOm = new HashMap<>();
        berlinGermanyOm.put("latitude", 52.5244);
        berlinGermanyOm.put("longitude", 13.4105);
        berlinGermanyOm.put("name", "Berlin");
        berlinGermanyOm.put("admin1", "Berlin");
        berlinGermanyOm.put("country", "Germany");
        berlinGermanyOm.put("country_code", "DE");

        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("geocoding-api.open-meteo.com")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of(berlinDelawareOm, berlinGermanyOm)));

        Map<String, Object> omResult = geocodingService.geocodeCity("Berlin, DE");
        assertNotNull(omResult);
        assertEquals("Berlin", omResult.get("name"));
        assertEquals("Germany", omResult.get("country"));
        assertEquals(52.5244, omResult.get("latitude"));
    }

    @Test
    void geocodeCity_LondonCa_SelectsOntarioCanadaOverCalifornia() {
        Map<String, Object> londonCaliforniaOw = new HashMap<>();
        londonCaliforniaOw.put("lat", 36.4761);
        londonCaliforniaOw.put("lon", -119.4432);
        londonCaliforniaOw.put("name", "London");
        londonCaliforniaOw.put("state", "California");
        londonCaliforniaOw.put("country", "US");

        Map<String, Object> londonOntarioOw = new HashMap<>();
        londonOntarioOw.put("lat", 42.9834);
        londonOntarioOw.put("lon", -81.2330);
        londonOntarioOw.put("name", "London");
        londonOntarioOw.put("state", "Ontario");
        londonOntarioOw.put("country", "CA");

        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenReturn(new ResponseEntity<>(List.of(londonCaliforniaOw, londonOntarioOw), HttpStatus.OK));

        Map<String, Object> owResult = geocodingService.geocodeCity("London, CA");
        assertNotNull(owResult);
        assertEquals("London", owResult.get("name"));
        assertEquals("Ontario", owResult.get("admin1"));
        assertEquals("CA", owResult.get("country"));
        assertEquals(42.9834, owResult.get("latitude"));

        ReflectionTestUtils.setField(geocodingService, "openWeatherApiKey", "");

        Map<String, Object> londonCaliforniaOm = new HashMap<>();
        londonCaliforniaOm.put("latitude", 36.4761);
        londonCaliforniaOm.put("longitude", -119.4432);
        londonCaliforniaOm.put("name", "London");
        londonCaliforniaOm.put("admin1", "California");
        londonCaliforniaOm.put("country", "United States");
        londonCaliforniaOm.put("country_code", "US");

        Map<String, Object> londonOntarioOm = new HashMap<>();
        londonOntarioOm.put("latitude", 42.9834);
        londonOntarioOm.put("longitude", -81.2330);
        londonOntarioOm.put("name", "London");
        londonOntarioOm.put("admin1", "Ontario");
        londonOntarioOm.put("country", "Canada");
        londonOntarioOm.put("country_code", "CA");

        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("geocoding-api.open-meteo.com")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of(londonCaliforniaOm, londonOntarioOm)));

        Map<String, Object> omResult = geocodingService.geocodeCity("London, CA");
        assertNotNull(omResult);
        assertEquals("London", omResult.get("name"));
        assertEquals("Ontario", omResult.get("admin1"));
        assertEquals("Canada", omResult.get("country"));
        assertEquals(42.9834, omResult.get("latitude"));
    }

    @Test
    void searchCities_EnforcesBoundaryOnNonFinalTokensAndPrefixOnFinalToken() {
        ReflectionTestUtils.setField(geocodingService, "openWeatherApiKey", "");

        Map<String, Object> berlinchen = new HashMap<>();
        berlinchen.put("id", 100);
        berlinchen.put("name", "Berlinchen");
        berlinchen.put("admin1", "Brandenburg");
        berlinchen.put("country", "Germany");
        berlinchen.put("country_code", "DE");
        berlinchen.put("latitude", 53.2000);
        berlinchen.put("longitude", 12.5000);

        Map<String, Object> berlin = new HashMap<>();
        berlin.put("id", 101);
        berlin.put("name", "Berlin");
        berlin.put("admin1", "Berlin");
        berlin.put("country", "Germany");
        berlin.put("country_code", "DE");
        berlin.put("latitude", 52.5244);
        berlin.put("longitude", 13.4105);

        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("geocoding-api.open-meteo.com")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of(berlinchen, berlin)));

        List<Map<String, Object>> results = geocodingService.searchCities("Berlin, Ge");
        assertEquals(1, results.size());
        assertEquals("Berlin", results.get(0).get("name"));
        assertEquals("Germany", results.get(0).get("country"));
    }

    @Test
    void geocodeCity_NullOpenMeteoResponseWithNoRespondingProvider_ThrowsBadGateway() {
        when(restTemplate.getForEntity(argThat((URI u) -> u != null && u.toString().contains("api.openweathermap.org")), eq(List.class)))
                .thenThrow(new RuntimeException("OpenWeather timeout"));
        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("geocoding-api.open-meteo.com")), eq(Map.class)))
                .thenReturn(null);

        UpstreamServiceException ex = assertThrows(UpstreamServiceException.class,
                () -> geocodingService.geocodeCity("Paris"));
        assertEquals(HttpStatus.BAD_GATEWAY, ex.getStatus());
        assertEquals("Geocoding services unavailable", ex.getMessage());
    }

    @Test
    void geocodeCity_RejectsOutOfRangeCoordinatesAndHandlesNfdNormalization() {
        ReflectionTestUtils.setField(geocodingService, "openWeatherApiKey", "");
        Map<String, Object> badCoords = new HashMap<>();
        badCoords.put("latitude", 95.0);
        badCoords.put("longitude", 2.0);
        badCoords.put("name", "InvalidLat");
        badCoords.put("country", "FR");

        Map<String, Object> montreal = new HashMap<>();
        montreal.put("latitude", 45.5017);
        montreal.put("longitude", -73.5673);
        montreal.put("name", "Montr\u00e9al");
        montreal.put("country", "Canada");

        when(restTemplate.getForObject(argThat((URI u) -> u != null && u.toString().contains("open-meteo.com")), eq(Map.class)))
                .thenReturn(Map.of("results", List.of(badCoords, montreal)));

        Map<String, Object> matched = geocodingService.geocodeCity("Montre\u0301al");
        assertEquals("Montr\u00e9al", matched.get("name"));
    }

    @Test
    void sanitizeErrorForLog_RedactsAppIdAndCrLf() {
        String sanitized = ReflectionTestUtils.invokeMethod(
                GeocodingService.class,
                "sanitizeErrorForLog",
                new RuntimeException("GET https://api.openweathermap.org/geo/1.0/direct?q=Paris&appid=KEY999\r\nline2"));
        assertNotNull(sanitized);
        assertFalse(sanitized.contains("KEY999"));
        assertTrue(sanitized.contains("appid=***"));
        assertFalse(sanitized.contains("\r"));
        assertFalse(sanitized.contains("\n"));
    }
}
