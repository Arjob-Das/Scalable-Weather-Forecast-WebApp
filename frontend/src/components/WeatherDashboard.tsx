import React from 'react';

interface PredictionItem {
  date: string;
  temp_mean: number;
  temp_max: number;
  temp_min: number;
  humidity_mean: number;
  precipitation: number;
  wind_speed: number;
  shortwave_radiation: number;
  dew_point: number;
  snowfall: number;
  wind_gusts: number;
  soil_temp: number;
  soil_moisture: number;
  ml_pred: number;
  ml_pred_max: number;
  ml_pred_min: number;
  ml_pred_humidity: number;
  ml_pred_precipitation: number;
  ml_pred_wind_speed: number;
  ml_pred_shortwave_radiation: number;
  ml_pred_dew_point: number;
  ml_pred_snowfall: number;
  ml_pred_wind_gusts: number;
  ml_pred_soil_temp: number;
  ml_pred_soil_moisture: number;
}

interface WeatherResponse {
  location: string;
  latitude: number;
  longitude: number;
  weather: {
    current_weather: {
      temperature: number;
      windspeed: number;
      weathercode: number;
      time: string;
    };
    daily: {
      time: string[];
      temperature_2m_max: number[];
      temperature_2m_min: number[];
      temperature_2m_mean: number[];
    };
  };
  ml?: {
    predictions?: PredictionItem[];
  };
}

interface WeatherDashboardProps {
  data: WeatherResponse;
  backendUrl: string;
  chartToken: number;
  onFieldClick: (type: 'temperature' | 'humidity' | 'precipitation' | 'wind_radiation') => void;
}

export const WeatherDashboard: React.FC<WeatherDashboardProps> = ({ data, backendUrl, chartToken, onFieldClick }) => {
  const { location, latitude, longitude, weather, ml } = data;

  const current = weather.current_weather;
  const predictions = ml?.predictions || [];

  const getWeatherCodeText = (code: number) => {
    // Basic WMO Weather interpretation codes
    if (code === 0) return 'Clear Sky';
    if (code >= 1 && code <= 3) return 'Mainly Clear / Partly Cloudy';
    if (code === 45 || code === 48) return 'Foggy';
    if (code >= 51 && code <= 55) return 'Drizzle';
    if (code >= 61 && code <= 65) return 'Rainy';
    if (code >= 71 && code <= 75) return 'Snowy';
    if (code >= 80 && code <= 82) return 'Rain Showers';
    if (code >= 95 && code <= 99) return 'Thunderstorm';
    return 'Cloudy';
  };

  const formatDate = (dateStr: string) => {
    const days = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
    const date = new Date(dateStr);
    return {
      day: days[date.getDay()],
      dateLabel: date.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
    };
  };

  return (
    <div className="dashboard-col">
      {/* Current Weather Card */}
      <div className="glass-panel dashboard-card animate-fade-in">
        <div className="weather-hero">
          <div className="hero-main">
            <span className="coords">Latitude: {latitude.toFixed(4)} • Longitude: {longitude.toFixed(4)}</span>
            <h2 className="city-title">{location}</h2>
            <div className="temp-container">
              <span className="current-temp">{current.temperature.toFixed(1)}</span>
              <span className="temp-unit">°C</span>
            </div>
            <span className="weather-desc">{getWeatherCodeText(current.weathercode)}</span>
          </div>

          <div className="hero-details">
            <div className="weather-stat-card">
              <span className="stat-label">Wind Speed</span>
              <span className="stat-value">{current.windspeed} km/h</span>
            </div>
            <div className="weather-stat-card">
              <span className="stat-label">System Time</span>
              <span className="stat-value" style={{ fontSize: '0.85rem' }}>
                {new Date(current.time).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })}
              </span>
            </div>
            {predictions.length > 0 && (
              <>
                <div className="weather-stat-card">
                  <span className="stat-label">Humidity (Avg)</span>
                  <span className="stat-value">{predictions[0].humidity_mean.toFixed(0)}%</span>
                </div>
                <div className="weather-stat-card">
                  <span className="stat-label">Precipitation</span>
                  <span className="stat-value">{predictions[0].precipitation.toFixed(1)} mm</span>
                </div>
              </>
            )}
          </div>
        </div>
      </div>

      {/* Biophysical & Crop Conditions Grid */}
      {predictions.length > 0 && (
        <div className="biophysical-grid animate-fade-in" style={{ animationDelay: '0.05s', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1rem', marginBottom: '2rem' }}>
          <div className="glass-panel stat-box-premium" style={{ display: 'flex', alignItems: 'center', gap: '1rem', padding: '1.25rem', borderRadius: '12px', background: 'rgba(255, 255, 255, 0.03)', border: '1px solid rgba(255, 255, 255, 0.05)' }}>
            <div className="stat-icon-wrapper" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', width: '42px', height: '42px', borderRadius: '10px', background: 'rgba(0, 245, 212, 0.1)', color: '#00f5d4' }}>
              <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 2v20"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column' }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', fontWeight: 500 }}>Dew Point</span>
              <span style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '0.1rem' }}>{predictions[0].dew_point?.toFixed(1) ?? 'N/A'} °C</span>
              <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '0.1rem' }}>ML: {predictions[0].ml_pred_dew_point?.toFixed(1) ?? 'N/A'} °C</span>
            </div>
          </div>

          <div className="glass-panel stat-box-premium" style={{ display: 'flex', alignItems: 'center', gap: '1rem', padding: '1.25rem', borderRadius: '12px', background: 'rgba(255, 255, 255, 0.03)', border: '1px solid rgba(255, 255, 255, 0.05)' }}>
            <div className="stat-icon-wrapper" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', width: '42px', height: '42px', borderRadius: '10px', background: 'rgba(0, 187, 249, 0.1)', color: '#00bbf9' }}>
              <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M2 4h20v14H2z"/><path d="M6 18H2v4h20v-4h-4"/><path d="m6 14 3-3h6l3 3"/></svg>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column' }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', fontWeight: 500 }}>Soil Temperature</span>
              <span style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '0.1rem' }}>{predictions[0].soil_temp?.toFixed(1) ?? 'N/A'} °C</span>
              <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '0.1rem' }}>ML: {predictions[0].ml_pred_soil_temp?.toFixed(1) ?? 'N/A'} °C</span>
            </div>
          </div>

          <div className="glass-panel stat-box-premium" style={{ display: 'flex', alignItems: 'center', gap: '1rem', padding: '1.25rem', borderRadius: '12px', background: 'rgba(255, 255, 255, 0.03)', border: '1px solid rgba(255, 255, 255, 0.05)' }}>
            <div className="stat-icon-wrapper" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', width: '42px', height: '42px', borderRadius: '10px', background: 'rgba(254, 228, 64, 0.1)', color: '#fee440' }}>
              <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 2a5 5 0 0 0-5 5v3a5 5 0 0 0 10 0V7a5 5 0 0 0-5-5z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/></svg>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column' }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', fontWeight: 500 }}>Soil Moisture</span>
              <span style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '0.1rem' }}>{predictions[0].soil_moisture?.toFixed(2) ?? 'N/A'} m³/m³</span>
              <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '0.1rem' }}>ML: {predictions[0].ml_pred_soil_moisture?.toFixed(2) ?? 'N/A'}</span>
            </div>
          </div>

          <div className="glass-panel stat-box-premium" style={{ display: 'flex', alignItems: 'center', gap: '1rem', padding: '1.25rem', borderRadius: '12px', background: 'rgba(255, 255, 255, 0.03)', border: '1px solid rgba(255, 255, 255, 0.05)' }}>
            <div className="stat-icon-wrapper" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', width: '42px', height: '42px', borderRadius: '10px', background: 'rgba(255, 0, 110, 0.1)', color: '#ff006e' }}>
              <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column' }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', fontWeight: 500 }}>Wind Gusts</span>
              <span style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '0.1rem' }}>{predictions[0].wind_gusts?.toFixed(1) ?? 'N/A'} km/h</span>
              <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '0.1rem' }}>ML: {predictions[0].ml_pred_wind_gusts?.toFixed(1) ?? 'N/A'} km/h</span>
            </div>
          </div>

          <div className="glass-panel stat-box-premium" style={{ display: 'flex', alignItems: 'center', gap: '1rem', padding: '1.25rem', borderRadius: '12px', background: 'rgba(255, 255, 255, 0.03)', border: '1px solid rgba(255, 255, 255, 0.05)' }}>
            <div className="stat-icon-wrapper" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', width: '42px', height: '42px', borderRadius: '10px', background: 'rgba(162, 210, 255, 0.1)', color: '#a2d2ff' }}>
              <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="m20 12-8-8-8 8h16z"/><path d="M12 4v16"/></svg>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column' }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', fontWeight: 500 }}>Snowfall Sum</span>
              <span style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '0.1rem' }}>{predictions[0].snowfall?.toFixed(1) ?? 'N/A'} cm</span>
              <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '0.1rem' }}>ML: {predictions[0].ml_pred_snowfall?.toFixed(1) ?? 'N/A'} cm</span>
            </div>
          </div>
        </div>
      )}
 
      {/* Model Predictions & Comparison Charts Grid */}
      <div className="charts-grid">
        {/* Temperature Forecast Card */}
        <div className="glass-panel dashboard-card animate-fade-in clickable-card" style={{ animationDelay: '0.1s', position: 'relative' }} onClick={() => onFieldClick('temperature')}>
          <h3 className="card-title">
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>
            Temperature Envelope (°C)
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginBottom: '1rem' }}>
            Comparing global LSTM pre-trained predictions vs Open-Meteo temperature envelope forecast.
          </p>
          <div className="chart-img-container" style={{ marginTop: '0.5rem', borderRadius: '8px' }}>
            <img
              src={`${backendUrl}/api/weather/chart?latitude=${latitude}&longitude=${longitude}&type=temperature&t=${chartToken}`}
              className="chart-img"
              alt="Temperature Forecast Graph"
              onError={(e) => {
                (e.target as HTMLImageElement).style.display = 'none';
              }}
            />
          </div>
          <div className="hover-callout" style={{
            position: 'absolute',
            bottom: '12px',
            right: '12px',
            background: 'rgba(255, 255, 255, 0.05)',
            color: 'var(--text-secondary)',
            padding: '4px 8px',
            borderRadius: '6px',
            fontSize: '0.7rem',
            fontWeight: 600,
            display: 'flex',
            alignItems: 'center',
            gap: '4px',
            border: '1px solid rgba(255, 255, 255, 0.1)',
            pointerEvents: 'none'
          }}>
            <svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M15 3h6v6"/><path d="M9 21H3v-6"/><path d="M21 3l-7 7"/><path d="M3 21l7-7"/></svg>
            Interactive View
          </div>
        </div>

        {/* Relative Humidity Card */}
        <div className="glass-panel dashboard-card animate-fade-in clickable-card" style={{ animationDelay: '0.12s', position: 'relative' }} onClick={() => onFieldClick('humidity')}>
          <h3 className="card-title">
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/><path d="M2 12h20"/></svg>
            Relative Humidity (%)
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginBottom: '1rem' }}>
            LSTM predicted relative humidity vs physical model forecast.
          </p>
          <div className="chart-img-container" style={{ marginTop: '0.5rem', borderRadius: '8px' }}>
            <img
              src={`${backendUrl}/api/weather/chart?latitude=${latitude}&longitude=${longitude}&type=humidity&t=${chartToken}`}
              className="chart-img"
              alt="Humidity Forecast Graph"
              onError={(e) => {
                (e.target as HTMLImageElement).style.display = 'none';
              }}
            />
          </div>
          <div className="hover-callout" style={{
            position: 'absolute',
            bottom: '12px',
            right: '12px',
            background: 'rgba(255, 255, 255, 0.05)',
            color: 'var(--text-secondary)',
            padding: '4px 8px',
            borderRadius: '6px',
            fontSize: '0.7rem',
            fontWeight: 600,
            display: 'flex',
            alignItems: 'center',
            gap: '4px',
            border: '1px solid rgba(255, 255, 255, 0.1)',
            pointerEvents: 'none'
          }}>
            <svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M15 3h6v6"/><path d="M9 21H3v-6"/><path d="M21 3l-7 7"/><path d="M3 21l7-7"/></svg>
            Interactive View
          </div>
        </div>

        {/* Precipitation Forecast Card */}
        <div className="glass-panel dashboard-card animate-fade-in clickable-card" style={{ animationDelay: '0.14s', position: 'relative' }} onClick={() => onFieldClick('precipitation')}>
          <h3 className="card-title">
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M20 17.58A5 5 0 0 0 18 8h-1.26A8 8 0 1 0 4 16.25"/><path d="M8 16v.01"/><path d="M8 20v.01"/><path d="M12 18v.01"/><path d="M12 22v.01"/><path d="M16 16v.01"/><path d="M16 20v.01"/></svg>
            Precipitation Forecast (mm)
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginBottom: '1rem' }}>
            LSTM predicted precipitation vs physical model forecast.
          </p>
          <div className="chart-img-container" style={{ marginTop: '0.5rem', borderRadius: '8px' }}>
            <img
              src={`${backendUrl}/api/weather/chart?latitude=${latitude}&longitude=${longitude}&type=precipitation&t=${chartToken}`}
              className="chart-img"
              alt="Precipitation Forecast Graph"
              onError={(e) => {
                (e.target as HTMLImageElement).style.display = 'none';
              }}
            />
          </div>
          <div className="hover-callout" style={{
            position: 'absolute',
            bottom: '12px',
            right: '12px',
            background: 'rgba(255, 255, 255, 0.05)',
            color: 'var(--text-secondary)',
            padding: '4px 8px',
            borderRadius: '6px',
            fontSize: '0.7rem',
            fontWeight: 600,
            display: 'flex',
            alignItems: 'center',
            gap: '4px',
            border: '1px solid rgba(255, 255, 255, 0.1)',
            pointerEvents: 'none'
          }}>
            <svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M15 3h6v6"/><path d="M9 21H3v-6"/><path d="M21 3l-7 7"/><path d="M3 21l7-7"/></svg>
            Interactive View
          </div>
        </div>

        {/* Wind & Solar Radiation Card */}
        <div className="glass-panel dashboard-card animate-fade-in clickable-card" style={{ animationDelay: '0.16s', position: 'relative' }} onClick={() => onFieldClick('wind_radiation')}>
          <h3 className="card-title">
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M9.59 4.59A2 2 0 1 1 11 8H2"/><path d="M12.59 19.41A2 2 0 1 0 14 16H2"/><path d="M15.83 8.24a2.5 2.5 0 1 1 2.33 3.76H2"/></svg>
            Wind & Solar Radiation
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginBottom: '1rem' }}>
            LSTM predicted wind speed and solar radiation vs physical model forecast.
          </p>
          <div className="chart-img-container" style={{ marginTop: '0.5rem', borderRadius: '8px' }}>
            <img
              src={`${backendUrl}/api/weather/chart?latitude=${latitude}&longitude=${longitude}&type=wind_radiation&t=${chartToken}`}
              className="chart-img"
              alt="Wind and Radiation Graph"
              onError={(e) => {
                (e.target as HTMLImageElement).style.display = 'none';
              }}
            />
          </div>
          <div className="hover-callout" style={{
            position: 'absolute',
            bottom: '12px',
            right: '12px',
            background: 'rgba(255, 255, 255, 0.05)',
            color: 'var(--text-secondary)',
            padding: '4px 8px',
            borderRadius: '6px',
            fontSize: '0.7rem',
            fontWeight: 600,
            display: 'flex',
            alignItems: 'center',
            gap: '4px',
            border: '1px solid rgba(255, 255, 255, 0.1)',
            pointerEvents: 'none'
          }}>
            <svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M15 3h6v6"/><path d="M9 21H3v-6"/><path d="M21 3l-7 7"/><path d="M3 21l7-7"/></svg>
            Interactive View
          </div>
        </div>
      </div>


      {/* Forecast Data Table Card */}
      {predictions.length > 0 && (
        <div className="glass-panel dashboard-card animate-fade-in" style={{ animationDelay: '0.2s' }}>
          <h3 className="card-title">
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 3v19"/><path d="M5 12h14"/></svg>
            7-Day Forecast Comparison Table
          </h3>
          <div className="table-container">
            <table className="forecast-table">
              <thead>
                <tr>
                  <th>Day</th>
                  <th>Open-Meteo Forecast</th>
                  <th>ML Predicted Forecast</th>
                  <th>Temp Var</th>
                  <th>Humidity (API vs ML)</th>
                  <th>Precip (API vs ML)</th>
                  <th>Wind (API vs ML)</th>
                  <th>Solar Rad (API vs ML)</th>
                </tr>
              </thead>
              <tbody>
                {predictions.map((item, idx) => {
                  const dateInfo = formatDate(item.date);
                  const diff = item.ml_pred - item.temp_mean;
                  const diffClass = diff > 0.5 ? 'warmer' : diff < -0.5 ? 'cooler' : 'same';
                  const diffText = diff > 0.5 ? `+${diff.toFixed(1)}°C` : diff < -0.5 ? `${diff.toFixed(1)}°C` : '0.0°C';

                  const apiTempMinMax = `(${item.temp_min.toFixed(1)}°C - ${item.temp_max.toFixed(1)}°C)`;
                  const mlTempMinMax = `(${item.ml_pred_min.toFixed(1)}°C - ${item.ml_pred_max.toFixed(1)}°C)`;

                  return (
                    <tr key={idx}>
                      <td className="forecast-date">
                        <div>{dateInfo.day}</div>
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{dateInfo.dateLabel}</div>
                      </td>
                      <td className="forecast-api-temp">
                        <div><strong>{item.temp_mean.toFixed(1)}°C</strong></div>
                        <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{apiTempMinMax}</div>
                      </td>
                      <td className="forecast-ml-temp">
                        <div><strong>{item.ml_pred.toFixed(1)}°C</strong></div>
                        <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{mlTempMinMax}</div>
                      </td>
                      <td className={`forecast-diff ${diffClass}`}>
                        {diffText} {diffClass === 'warmer' ? '↑' : diffClass === 'cooler' ? '↓' : '•'}
                      </td>
                      <td>{item.humidity_mean.toFixed(0)}% vs <strong>{item.ml_pred_humidity.toFixed(0)}%</strong></td>
                      <td>{item.precipitation.toFixed(1)} vs <strong>{item.ml_pred_precipitation.toFixed(1)} mm</strong></td>
                      <td>{item.wind_speed ? item.wind_speed.toFixed(1) : '0.0'} vs <strong>{item.ml_pred_wind_speed ? item.ml_pred_wind_speed.toFixed(1) : '0.0'} km/h</strong></td>
                      <td>{item.shortwave_radiation ? item.shortwave_radiation.toFixed(1) : '0.0'} vs <strong>{item.ml_pred_shortwave_radiation ? item.ml_pred_shortwave_radiation.toFixed(1) : '0.0'} MJ/m²</strong></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
