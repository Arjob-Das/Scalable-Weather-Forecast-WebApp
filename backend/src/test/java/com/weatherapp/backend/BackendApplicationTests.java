package com.weatherapp.backend;

import com.weatherapp.backend.repository.WeatherQueryRepository;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.mock.mockito.MockBean;

@SpringBootTest(properties = {
		"spring.autoconfigure.exclude=org.springframework.boot.autoconfigure.jdbc.DataSourceAutoConfiguration,org.springframework.boot.autoconfigure.orm.jpa.HibernateJpaAutoConfiguration,org.springframework.boot.autoconfigure.jdbc.DataSourceTransactionManagerAutoConfiguration"
})
class BackendApplicationTests {

	@MockBean
	private WeatherQueryRepository weatherQueryRepository;

	@Test
	void contextLoads() {
	}

}
