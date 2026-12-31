package com.weatherapp.backend.service;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.util.UriComponentsBuilder;

import java.net.URI;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;

@Service
@SuppressWarnings("unchecked")
public class GeocodingService {

    private static final Logger log = LoggerFactory.getLogger(GeocodingService.class);
    private static final Pattern APOSTROPHE_PATTERN = Pattern.compile("['\\u2018\\u2019\\u02BC]");
    private static final Pattern NON_ALNUM_PATTERN = Pattern.compile("[^\\p{L}\\p{N}]+");
    private static final Pattern APPID_QUERY_PARAM = Pattern.compile("(?i)(appid=)[^&\\s\"']+");

    private final RestTemplate restTemplate;

    @Value("${openweather.api.key:}")
    private String openWeatherApiKey;

    public GeocodingService() {
        SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout(10_000);
        factory.setReadTimeout(15_000);
        this.restTemplate = new RestTemplate(factory);
    }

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

    private static boolean isValidCoordinatePair(double lat, double lon) {
        return Double.isFinite(lat) && Double.isFinite(lon)
                && lat >= -90.0 && lat <= 90.0
                && lon >= -180.0 && lon <= 180.0;
    }

    private static String normalizeText(String value) {
        if (value == null) {
            return "";
        }
        String nfc = Normalizer.normalize(value, Normalizer.Form.NFC);
        String withoutApostrophes = APOSTROPHE_PATTERN.matcher(nfc).replaceAll("");
        return NON_ALNUM_PATTERN.matcher(withoutApostrophes).replaceAll(" ").trim();
    }

    private static List<String> tokenize(String value) {
        String normalized = normalizeText(value);
        if (normalized.isEmpty()) {
            return List.of();
        }
        return List.of(normalized.split(" "));
    }

    private static boolean matchesTokensInOrder(List<String> tokens, String searchableFullName, boolean requireExactLast) {
        if (tokens.isEmpty() || searchableFullName == null || searchableFullName.isEmpty()) {
            return false;
        }
        String[] words = searchableFullName.toLowerCase(Locale.ROOT).split(" ");
        int wordIdx = 0;
        for (int i = 0; i < tokens.size(); i++) {
            String token = tokens.get(i).toLowerCase(Locale.ROOT);
            boolean requireExact = requireExactLast || i < tokens.size() - 1;
            boolean matched = false;
            while (wordIdx < words.length) {
                String word = words[wordIdx++];
                if (requireExact ? word.equals(token) : word.startsWith(token)) {
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                return false;
            }
        }
        return true;
    }

    private static String extractCitySegment(String query, List<String> tokens) {
        String[] segments = query.split(",", -1);
        for (String segment : segments) {
            String trimmed = segment.trim();
            if (!normalizeText(trimmed).isEmpty()) {
                return trimmed;
            }
        }
        return tokens.get(0);
    }

    private static String resolveCountryName(String countryCode) {
        if (countryCode == null || countryCode.isBlank()) {
            return null;
        }
        String trimmed = countryCode.trim();
        try {
            String display = Locale.of("", trimmed).getDisplayCountry(Locale.US);
            return (display != null && !display.isBlank()) ? display : trimmed;
        } catch (Exception e) {
            return trimmed;
        }
    }

    private static String buildSearchableFullName(String name, String region, String countryName, String countryCode) {
        StringBuilder sb = new StringBuilder();
        if (name != null && !name.isBlank()) {
            sb.append(name);
        }
        if (region != null && !region.isBlank()) {
            sb.append(' ').append(region);
        }
        if (countryName != null && !countryName.isBlank()) {
            sb.append(' ').append(countryName);
        }
        if (countryCode != null && !countryCode.isBlank()
                && (countryName == null || !countryCode.equalsIgnoreCase(countryName))) {
            sb.append(' ').append(countryCode);
        }
        return normalizeText(sb.toString());
    }

    private static boolean areCoordinatesNear(double lat1, double lon1, double lat2, double lon2) {
        if (Math.abs(lat1 - lat2) >= 0.05) {
            return false;
        }
        double lonDiff = Math.abs(lon1 - lon2);
        return lonDiff < 0.05 || lonDiff > 359.95;
    }

    private static boolean hasNearbySuggestion(List<Map<String, Object>> list, double lat, double lon) {
        for (Map<String, Object> existing : list) {
            if (existing.get("latitude") instanceof Number existingLat
                    && existing.get("longitude") instanceof Number existingLon
                    && areCoordinatesNear(existingLat.doubleValue(), existingLon.doubleValue(), lat, lon)) {
                return true;
            }
        }
        return false;
    }

    public Map<String, Object> geocodeCity(String cityName) {
        if (cityName == null || cityName.trim().isEmpty()) {
            throw new IllegalArgumentException("City name cannot be empty");
        }

        List<String> tokens = tokenize(cityName);
        if (tokens.isEmpty()) {
            throw new IllegalArgumentException("City name cannot be empty");
        }

        String apiSearchTerm = extractCitySegment(cityName, tokens);
        String normalizedCitySegment = normalizeText(apiSearchTerm);
        boolean anyProviderResponded = false;

        // Try OpenWeather first when an API key is configured
        if (hasOpenWeatherKey()) {
            try {
                URI geocodeUri = UriComponentsBuilder
                        .fromHttpUrl("https://api.openweathermap.org/geo/1.0/direct")
                        .queryParam("q", "{q}")
                        .queryParam("limit", 10)
                        .queryParam("appid", "{appid}")
                        .encode()
                        .buildAndExpand(apiSearchTerm, trimmedOpenWeatherKey())
                        .toUri();
                ResponseEntity<List> response = restTemplate.getForEntity(geocodeUri, List.class);
                if (response != null && response.getStatusCode().is2xxSuccessful() && response.getBody() != null) {
                    anyProviderResponded = true;
                    if (!response.getBody().isEmpty()) {
                        List<Map<String, Object>> results = (List<Map<String, Object>>) response.getBody();
                        Map<String, Object> bestMatch = findBestMatchOpenWeather(
                                results, normalizedCitySegment, tokens);
                        if (bestMatch != null) {
                            return bestMatch;
                        }
                    }
                }
            } catch (Exception e) {
                log.warn("OpenWeather geocoding failed, trying fallback to Open-Meteo: {}", sanitizeErrorForLog(e));
            }
        }

        // Fallback to Open-Meteo Geocoding
        try {
            URI openMeteoUri = UriComponentsBuilder
                    .fromHttpUrl("https://geocoding-api.open-meteo.com/v1/search")
                    .queryParam("name", "{name}")
                    .queryParam("count", 20)
                    .queryParam("language", "en")
                    .queryParam("format", "json")
                    .encode()
                    .buildAndExpand(apiSearchTerm)
                    .toUri();
            Map<String, Object> response = restTemplate.getForObject(openMeteoUri, Map.class);
            if (response != null) {
                anyProviderResponded = true;
                if (response.get("results") instanceof List<?> results && !results.isEmpty()) {
                    Map<String, Object> bestMatch = findBestMatchOpenMeteo(
                            (List<Map<String, Object>>) results, normalizedCitySegment, tokens);
                    if (bestMatch != null) {
                        return bestMatch;
                    }
                }
            }
        } catch (Exception e) {
            log.error("Open-Meteo fallback geocoding failed: {}", sanitizeErrorForLog(e));
        }

        if (!anyProviderResponded) {
            throw new UpstreamServiceException(HttpStatus.BAD_GATEWAY, "Geocoding services unavailable");
        }
        throw new UpstreamServiceException(HttpStatus.NOT_FOUND, "City not found");
    }

    private Map<String, Object> findBestMatchOpenWeather(List<Map<String, Object>> results,
            String normalizedCitySegment, List<String> tokens) {
        Map<String, Object> exactAndRegexMatch = null;
        Map<String, Object> exactMatch = null;
        Map<String, Object> regexMatch = null;
        Map<String, Object> firstValid = null;

        for (Object entry : results) {
            if (!(entry instanceof Map<?, ?> rawResult)) {
                continue;
            }
            Map<String, Object> result = (Map<String, Object>) rawResult;
            if (!(result.get("lat") instanceof Number latNum) || !(result.get("lon") instanceof Number lonNum)) {
                continue;
            }
            if (!isValidCoordinatePair(latNum.doubleValue(), lonNum.doubleValue())) {
                continue;
            }
            String name = result.get("name") instanceof String s ? s.trim() : null;
            if (name == null || name.isBlank()) {
                continue;
            }
            if (firstValid == null) {
                firstValid = result;
            }

            String countryCode = result.get("country") instanceof String s && !s.isBlank() ? s.trim() : null;
            String state = result.get("state") instanceof String s && !s.isBlank() ? s.trim() : null;
            String countryName = resolveCountryName(countryCode);

            String searchableFullName = buildSearchableFullName(name, state, countryName, countryCode);
            boolean isExact = normalizeText(name).equalsIgnoreCase(normalizedCitySegment);
            boolean isRegex = matchesTokensInOrder(tokens, searchableFullName, true);
            if (isExact && isRegex && exactAndRegexMatch == null) {
                exactAndRegexMatch = result;
            }
            if (isExact && exactMatch == null) {
                exactMatch = result;
            }
            if (isRegex && regexMatch == null) {
                regexMatch = result;
            }
        }

        if (firstValid == null) {
            return null;
        }

        Map<String, Object> selected = exactAndRegexMatch != null ? exactAndRegexMatch
                : (regexMatch != null ? regexMatch
                : (exactMatch != null ? exactMatch : firstValid));

        String selectedName = selected.get("name") instanceof String s ? s.trim() : null;
        String selectedState = selected.get("state") instanceof String s && !s.isBlank() ? s.trim() : null;
        String selectedCountry = selected.get("country") instanceof String s && !s.isBlank() ? s.trim() : null;

        Map<String, Object> locationData = new HashMap<>();
        locationData.put("latitude", ((Number) selected.get("lat")).doubleValue());
        locationData.put("longitude", ((Number) selected.get("lon")).doubleValue());
        locationData.put("name", selectedName);
        locationData.put("state", selectedState);
        locationData.put("admin1", selectedState);
        locationData.put("country", selectedCountry);
        return locationData;
    }

    private Map<String, Object> findBestMatchOpenMeteo(List<Map<String, Object>> results,
            String normalizedCitySegment, List<String> tokens) {
        Map<String, Object> exactAndRegexMatch = null;
        Map<String, Object> exactMatch = null;
        Map<String, Object> regexMatch = null;
        Map<String, Object> firstValid = null;

        for (Object entry : results) {
            if (!(entry instanceof Map<?, ?> rawResult)) {
                continue;
            }
            Map<String, Object> result = (Map<String, Object>) rawResult;
            if (!(result.get("latitude") instanceof Number latNum)
                    || !(result.get("longitude") instanceof Number lonNum)) {
                continue;
            }
            if (!isValidCoordinatePair(latNum.doubleValue(), lonNum.doubleValue())) {
                continue;
            }
            String name = result.get("name") instanceof String s ? s.trim() : null;
            if (name == null || name.isBlank()) {
                continue;
            }
            if (firstValid == null) {
                firstValid = result;
            }

            String country = result.get("country") instanceof String s && !s.isBlank() ? s.trim() : null;
            String countryCode = result.get("country_code") instanceof String s && !s.isBlank() ? s.trim() : null;
            String countryName = country != null ? country : resolveCountryName(countryCode);
            String admin1 = result.get("admin1") instanceof String s && !s.isBlank() ? s.trim() : null;

            String searchableFullName = buildSearchableFullName(name, admin1, countryName, countryCode);
            boolean isExact = normalizeText(name).equalsIgnoreCase(normalizedCitySegment);
            boolean isRegex = matchesTokensInOrder(tokens, searchableFullName, true);
            if (isExact && isRegex && exactAndRegexMatch == null) {
                exactAndRegexMatch = result;
            }
            if (isExact && exactMatch == null) {
                exactMatch = result;
            }
            if (isRegex && regexMatch == null) {
                regexMatch = result;
            }
        }

        if (firstValid == null) {
            return null;
        }

        Map<String, Object> selected = exactAndRegexMatch != null ? exactAndRegexMatch
                : (regexMatch != null ? regexMatch
                : (exactMatch != null ? exactMatch : firstValid));

        String selectedName = selected.get("name") instanceof String s ? s.trim() : null;
        String selectedAdmin1 = selected.get("admin1") instanceof String s && !s.isBlank() ? s.trim() : null;
        String selectedCountry = selected.get("country") instanceof String s && !s.isBlank() ? s.trim() : null;
        if (selectedCountry == null && selected.get("country_code") instanceof String cc && !cc.isBlank()) {
            selectedCountry = resolveCountryName(cc);
        }

        Map<String, Object> locationData = new HashMap<>();
        locationData.put("latitude", ((Number) selected.get("latitude")).doubleValue());
        locationData.put("longitude", ((Number) selected.get("longitude")).doubleValue());
        locationData.put("name", selectedName);
        locationData.put("admin1", selectedAdmin1);
        locationData.put("country", selectedCountry);
        return locationData;
    }

    public List<Map<String, Object>> searchCities(String query) {
        if (query == null || query.trim().length() < 2) {
            return List.of();
        }

        List<String> tokens = tokenize(query);
        if (tokens.isEmpty()) {
            return List.of();
        }

        String apiSearchTerm = extractCitySegment(query, tokens);
        String normalizedCitySegment = normalizeText(apiSearchTerm);

        List<Map<String, Object>> suggestions = new ArrayList<>();

        // Try OpenWeather first when configured
        if (hasOpenWeatherKey()) {
            try {
                URI geocodeUri = UriComponentsBuilder
                        .fromHttpUrl("https://api.openweathermap.org/geo/1.0/direct")
                        .queryParam("q", "{q}")
                        .queryParam("limit", 10)
                        .queryParam("appid", "{appid}")
                        .encode()
                        .buildAndExpand(apiSearchTerm, trimmedOpenWeatherKey())
                        .toUri();
                ResponseEntity<List> response = restTemplate.getForEntity(geocodeUri, List.class);
                if (response != null && response.getStatusCode().is2xxSuccessful() && response.getBody() != null) {
                    List<Map<String, Object>> results = (List<Map<String, Object>>) response.getBody();
                    List<Map<String, Object>> exactMatches = new ArrayList<>();
                    List<Map<String, Object>> otherMatches = new ArrayList<>();
                    for (Object entry : results) {
                        if (!(entry instanceof Map<?, ?> rawRes)) {
                            continue;
                        }
                        Map<String, Object> res = (Map<String, Object>) rawRes;
                        if (!(res.get("lat") instanceof Number latNum) || !(res.get("lon") instanceof Number lonNum)) {
                            continue;
                        }
                        double lat = latNum.doubleValue();
                        double lon = lonNum.doubleValue();
                        if (!isValidCoordinatePair(lat, lon)) {
                            continue;
                        }
                        String name = res.get("name") instanceof String s ? s.trim() : null;
                        if (name == null || name.isBlank()) {
                            continue;
                        }
                        String state = res.get("state") instanceof String s && !s.isBlank() ? s.trim() : null;
                        String countryCode = res.get("country") instanceof String s && !s.isBlank() ? s.trim() : null;
                        String countryName = resolveCountryName(countryCode);

                        String searchableFullName = buildSearchableFullName(name, state, countryName, countryCode);
                        if (matchesTokensInOrder(tokens, searchableFullName, false)) {
                            if (hasNearbySuggestion(exactMatches, lat, lon)
                                    || hasNearbySuggestion(otherMatches, lat, lon)) {
                                continue;
                            }
                            Map<String, Object> sug = new HashMap<>();
                            sug.put("id", "ow-" + lat + "-" + lon);
                            sug.put("name", name);
                            sug.put("admin1", state);
                            sug.put("country", countryName);
                            sug.put("latitude", lat);
                            sug.put("longitude", lon);

                            if (normalizeText(name).equalsIgnoreCase(normalizedCitySegment)) {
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
                log.warn("OpenWeather search suggestions failed: {}", sanitizeErrorForLog(e));
            }
        }

        // Try Open-Meteo to supplement or fallback
        if (suggestions.size() < 5) {
            try {
                URI openMeteoUri = UriComponentsBuilder
                        .fromHttpUrl("https://geocoding-api.open-meteo.com/v1/search")
                        .queryParam("name", "{name}")
                        .queryParam("count", 20)
                        .queryParam("language", "en")
                        .queryParam("format", "json")
                        .encode()
                        .buildAndExpand(apiSearchTerm)
                        .toUri();
                Map<String, Object> response = restTemplate.getForObject(openMeteoUri, Map.class);
                if (response != null && response.get("results") instanceof List<?> results) {
                    List<Map<String, Object>> exactMatches = new ArrayList<>();
                    List<Map<String, Object>> otherMatches = new ArrayList<>();
                    for (Object entry : results) {
                        if (!(entry instanceof Map<?, ?> rawRes)) {
                            continue;
                        }
                        Map<String, Object> res = (Map<String, Object>) rawRes;
                        if (!(res.get("latitude") instanceof Number latNum)
                                || !(res.get("longitude") instanceof Number lonNum)) {
                            continue;
                        }
                        double lat = latNum.doubleValue();
                        double lon = lonNum.doubleValue();
                        if (!isValidCoordinatePair(lat, lon)) {
                            continue;
                        }
                        String name = res.get("name") instanceof String s ? s.trim() : null;
                        if (name == null || name.isBlank()) {
                            continue;
                        }
                        String admin1 = res.get("admin1") instanceof String s && !s.isBlank() ? s.trim() : null;
                        String country = res.get("country") instanceof String s && !s.isBlank() ? s.trim() : null;
                        String countryCode = res.get("country_code") instanceof String s && !s.isBlank() ? s.trim() : null;
                        String countryName = country != null ? country : resolveCountryName(countryCode);

                        String searchableFullName = buildSearchableFullName(name, admin1, countryName, countryCode);
                        if (matchesTokensInOrder(tokens, searchableFullName, false)) {
                            if (hasNearbySuggestion(suggestions, lat, lon)
                                    || hasNearbySuggestion(exactMatches, lat, lon)
                                    || hasNearbySuggestion(otherMatches, lat, lon)) {
                                continue;
                            }
                            Object rawId = res.get("id");
                            Map<String, Object> sug = new HashMap<>();
                            sug.put("id", "om-" + (rawId != null ? rawId : lat + "-" + lon));
                            sug.put("name", name);
                            sug.put("admin1", admin1);
                            sug.put("country", countryName);
                            sug.put("latitude", lat);
                            sug.put("longitude", lon);

                            if (normalizeText(name).equalsIgnoreCase(normalizedCitySegment)) {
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
                log.warn("Open-Meteo search suggestions failed: {}", sanitizeErrorForLog(e));
            }
        }

        if (suggestions.size() > 5) {
            return new ArrayList<>(suggestions.subList(0, 5));
        }
        return suggestions;
    }
}
