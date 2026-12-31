package com.weatherapp.backend.repository;

import com.weatherapp.backend.model.WeatherQuery;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Modifying;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.query.Param;
import org.springframework.stereotype.Repository;
import java.util.List;

@Repository
public interface WeatherQueryRepository extends JpaRepository<WeatherQuery, Long> {
    @Query(
        value = "SELECT * FROM ("
            + "SELECT DISTINCT ON (LOWER(TRIM(city_name)), ROUND(CAST(latitude AS numeric), 1), ROUND(CAST(longitude AS numeric), 1)) * "
            + "FROM weather_queries "
            + "ORDER BY LOWER(TRIM(city_name)), ROUND(CAST(latitude AS numeric), 1), ROUND(CAST(longitude AS numeric), 1), queried_at DESC NULLS LAST"
            + ") deduped ORDER BY queried_at DESC NULLS LAST LIMIT 50",
        nativeQuery = true
    )
    List<WeatherQuery> findRecentDistinctCities();

    @Modifying(clearAutomatically = true, flushAutomatically = true)
    @Query("DELETE FROM WeatherQuery q WHERE q.latitude IS NOT NULL AND q.longitude IS NOT NULL "
            + "AND ABS(q.latitude - :lat) < 0.05 "
            + "AND (ABS(q.longitude - :lon) < 0.05 OR ABS(q.longitude - :lon) > 359.95)")
    int deleteDuplicates(
            @Param("lat") Double lat,
            @Param("lon") Double lon);
}
