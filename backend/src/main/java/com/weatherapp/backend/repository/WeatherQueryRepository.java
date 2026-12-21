package com.weatherapp.backend.repository;

import com.weatherapp.backend.model.WeatherQuery;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.stereotype.Repository;
import java.util.List;
import java.util.Optional;

@Repository
public interface WeatherQueryRepository extends JpaRepository<WeatherQuery, Long> {

    List<WeatherQuery> findByCityNameIgnoreCaseOrderByQueriedAtDesc(String cityName);

    Optional<WeatherQuery> findFirstByCityNameIgnoreCaseOrderByQueriedAtDesc(String cityName);

    @Query(
        value = "SELECT * FROM ("
            + "SELECT DISTINCT ON (LOWER(TRIM(city_name))) * "
            + "FROM weather_queries "
            + "ORDER BY LOWER(TRIM(city_name)), queried_at DESC"
            + ") deduped ORDER BY queried_at DESC LIMIT 50",
        nativeQuery = true
    )
    List<WeatherQuery> findRecentDistinctCities();
}
