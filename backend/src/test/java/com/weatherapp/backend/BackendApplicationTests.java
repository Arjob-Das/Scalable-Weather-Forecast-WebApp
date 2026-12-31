package com.weatherapp.backend;

import com.weatherapp.backend.controller.WeatherController;
import com.weatherapp.backend.repository.WeatherQueryRepository;
import com.weatherapp.backend.service.WeatherService;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.transaction.PlatformTransactionManager;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

@SpringBootTest(properties = {
		"spring.autoconfigure.exclude=org.springframework.boot.autoconfigure.jdbc.DataSourceAutoConfiguration,org.springframework.boot.autoconfigure.orm.jpa.HibernateJpaAutoConfiguration,org.springframework.boot.autoconfigure.jdbc.DataSourceTransactionManagerAutoConfiguration"
})
class BackendApplicationTests {

	@MockitoBean
	private WeatherQueryRepository weatherQueryRepository;

	@MockitoBean
	private PlatformTransactionManager transactionManager;

	@Autowired
	private WeatherService weatherService;

	@Autowired
	private WeatherController weatherController;

	@Test
	void contextLoads() {
		assertNotNull(weatherService);
		assertNotNull(weatherController);
	}

	@Test
	void readyEndpointWithoutDataSource_ReturnsServiceUnavailable() {
		ResponseEntity<Map<String, String>> response = weatherController.ready();
		assertEquals(HttpStatus.SERVICE_UNAVAILABLE, response.getStatusCode());
		assertEquals(Map.of("status", "not_ready"), response.getBody());
	}

}
