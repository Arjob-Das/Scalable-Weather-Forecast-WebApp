package com.weatherapp.backend.model;

import com.fasterxml.jackson.annotation.JsonFormat;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.Index;
import jakarta.persistence.Table;
import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;
import java.time.LocalDateTime;

@Entity
@Table(
    name = "weather_queries",
    indexes = {
        @Index(name = "idx_weather_queries_queried_at", columnList = "queried_at"),
        @Index(name = "idx_weather_queries_city_name", columnList = "city_name")
    }
)
@Data
@NoArgsConstructor
@AllArgsConstructor
public class WeatherQuery {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(name = "city_name", length = 255, nullable = false)
    private String cityName;

    private Double latitude;
    private Double longitude;

    @JsonFormat(pattern = "yyyy-MM-dd'T'HH:mm:ss'Z'", timezone = "UTC")
    @Column(name = "queried_at")
    private LocalDateTime queriedAt;

    @Column(name = "temp_predicted_mean")
    private Double tempPredictedMean;

    private String description;
}
