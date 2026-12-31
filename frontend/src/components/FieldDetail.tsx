import { useState, useEffect, useRef } from 'react';

interface FieldDetailProps {
  city: string;
  latitude: number;
  longitude: number;
  type: 'temperature' | 'humidity' | 'precipitation' | 'wind_radiation';
  forecastData: any;
  onBack: () => void;
  backendUrl: string;
  chartToken: number;
}

// Helper: Calculate Pearson Correlation Coefficient between two arrays
function calculateCorrelation(x: number[], y: number[]) {
  const n = x.length;
  if (n === 0) return 0;
  const meanX = x.reduce((a, b) => a + b, 0) / n;
  const meanY = y.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let denX = 0;
  let denY = 0;
  for (let i = 0; i < n; i++) {
    const dx = x[i] - meanX;
    const dy = y[i] - meanY;
    num += dx * dy;
    denX += dx * dx;
    denY += dy * dy;
  }
  if (denX === 0 || denY === 0) return 0;
  return num / Math.sqrt(denX * denY);
}

export const FieldDetail = ({
  city,
  latitude,
  longitude,
  type,
  forecastData,
  onBack,
  backendUrl,
  chartToken,
}: FieldDetailProps) => {
  const [insights, setInsights] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Plotly-related states and refs
  const [plotlyLoaded, setPlotlyLoaded] = useState(false);
  const [isOverlayOpen, setIsOverlayOpen] = useState(false);
  const [scaleType, setScaleType] = useState<'linear' | 'log'>('linear');

  const chartRef = useRef<HTMLDivElement>(null);
  const heatmapRef = useRef<HTMLDivElement>(null);
  const plot3dRef = useRef<HTMLDivElement>(null);

  // Autodetect if Plotly is loaded from index.html CDN
  useEffect(() => {
    const checkPlotly = () => {
      if ((window as any).Plotly) {
        setPlotlyLoaded(true);
      } else {
        setTimeout(checkPlotly, 100);
      }
    };
    checkPlotly();
  }, []);

  // Fetch NLG AI Insights on mount/change — polls until ready when LLM is generating
  useEffect(() => {
    let cancelled = false;
    const MAX_POLL_MS = 10 * 60 * 1000; // 10 minutes
    const INITIAL_INTERVAL_MS = 5000;   // 5 s first retry
    const MAX_INTERVAL_MS = 15000;      // 15 s cap

    const fetchInsights = async () => {
      setLoading(true);
      setError(null);

      const startTime = Date.now();
      let interval = INITIAL_INTERVAL_MS;
      const queryParams = `city=${encodeURIComponent(
        city
      )}&latitude=${latitude}&longitude=${longitude}&type=${encodeURIComponent(type)}`;

      let pollingStatus = false;

      while (!cancelled) {
        try {
          const response = pollingStatus
            ? await fetch(`${backendUrl}/api/weather/insights/status?${queryParams}`)
            : await fetch(`${backendUrl}/api/weather/insights?${queryParams}`, {
                method: forecastData ? 'POST' : 'GET',
                headers: forecastData ? { 'Content-Type': 'application/json' } : undefined,
                body: forecastData ? JSON.stringify(forecastData) : undefined,
              });

          // If status cache entry vanished/expired during polling, re-trigger generation once
          if (pollingStatus && response.status === 404) {
            pollingStatus = false;
            continue;
          }

          if (!response.ok && response.status !== 202) {
            throw new Error('Failed to fetch AI insights');
          }

          const data = await response.json();

          // LLM is still generating — poll the lightweight status endpoint
          if (response.status === 202 || data.status === 'generating') {
            if (Date.now() - startTime > MAX_POLL_MS) {
              setError('AI insights are taking longer than expected. Please try again later.');
              setLoading(false);
              return;
            }
            pollingStatus = true;
            await new Promise(r => setTimeout(r, interval));
            interval = Math.min(interval * 1.5, MAX_INTERVAL_MS); // backoff
            continue;
          }

          if (!cancelled) {
            setInsights(data.insights);
            setLoading(false);
          }
          return;
        } catch (err: any) {
          if (!cancelled) {
            console.error('Insights error:', err);
            setError(err.message || 'Could not load AI insights');
            setLoading(false);
          }
          return;
        }
      }
    };

    fetchInsights();
    return () => { cancelled = true; };
  }, [city, latitude, longitude, type, backendUrl]);

  // Generate Plotly traces for the timeline overlay modal
  const getPlotlyTraces = () => {
    const traces: any[] = [];
    const hist = forecastData?.ml?.history || [];
    const pred = forecastData?.ml?.predictions || [];
    
    const histX = hist.map((d: any) => d.date);
    const predX = pred.map((d: any) => d.date);
    
    if (type === 'temperature') {
      // 1. History Envelope (fill)
      if (hist.length > 0 && hist[0].temp_min !== undefined) {
        const x = [...histX, ...[...histX].reverse()];
        const y = [...hist.map((d: any) => d.temp_max), ...[...hist.map((d: any) => d.temp_min)].reverse()];
        traces.push({
          x, y,
          fill: 'toself',
          fillcolor: 'rgba(58, 134, 200, 0.12)',
          line: { color: 'transparent' },
          name: 'History Temp Envelope',
          type: 'scatter',
          hoverinfo: 'skip',
          showlegend: true
        });
      }
      // 2. ML Envelope (fill)
      if (pred.length > 0 && pred[0].ml_pred_min !== undefined) {
        const x = [...predX, ...[...predX].reverse()];
        const y = [...pred.map((d: any) => d.ml_pred_max), ...[...pred.map((d: any) => d.ml_pred_min)].reverse()];
        traces.push({
          x, y,
          fill: 'toself',
          fillcolor: 'rgba(255, 0, 110, 0.12)',
          line: { color: 'transparent' },
          name: 'ML Temp Envelope',
          type: 'scatter',
          hoverinfo: 'skip',
          showlegend: true
        });
      }
      // 3. History Mean
      traces.push({
        x: histX,
        y: hist.map((d: any) => d.temp_mean),
        mode: 'lines+markers',
        name: 'History Temp Mean',
        line: { color: '#3a86c8', width: 2.5 },
        marker: { size: 6 },
        type: 'scatter'
      });
      // 4. Open-Meteo Mean
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.temp_mean),
        mode: 'lines+markers',
        name: 'Open-Meteo Temp Mean',
        line: { color: '#06d6a0', width: 1.5, dash: 'dash' },
        marker: { size: 6, symbol: 'x' },
        type: 'scatter'
      });
      // 5. ML Predicted Mean
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.ml_pred),
        mode: 'lines+markers',
        name: 'ML Predicted Temp Mean',
        line: { color: '#ff006e', width: 3 },
        marker: { size: 7, symbol: 'square' },
        type: 'scatter'
      });
      // 6. History Dew Point
      traces.push({
        x: histX,
        y: hist.map((d: any) => d.dew_point),
        mode: 'lines+markers',
        name: 'History Dew Point',
        line: { color: '#9b5de5', width: 2, dash: 'dot' },
        marker: { size: 5 },
        type: 'scatter'
      });
      // 7. ML Dew Point
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.ml_pred_dew_point),
        mode: 'lines+markers',
        name: 'ML Predicted Dew Point',
        line: { color: '#00f5d4', width: 2, dash: 'dot' },
        marker: { size: 6, symbol: 'diamond' },
        type: 'scatter'
      });
      // 8. History Soil Temp
      traces.push({
        x: histX,
        y: hist.map((d: any) => d.soil_temp),
        mode: 'lines+markers',
        name: 'History Soil Temp',
        line: { color: '#fee440', width: 2, dash: 'dashdot' },
        marker: { size: 5 },
        type: 'scatter'
      });
      // 9. ML Soil Temp
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.ml_pred_soil_temp),
        mode: 'lines+markers',
        name: 'ML Predicted Soil Temp',
        line: { color: '#f15bb5', width: 2, dash: 'dashdot' },
        marker: { size: 6, symbol: 'triangle-up' },
        type: 'scatter'
      });
    } else if (type === 'humidity') {
      traces.push({
        x: histX,
        y: hist.map((d: any) => d.humidity_mean),
        mode: 'lines+markers',
        name: 'History Humidity',
        line: { color: '#3a86c8', width: 2.5 },
        marker: { size: 6 },
        type: 'scatter'
      });
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.humidity_mean),
        mode: 'lines+markers',
        name: 'Open-Meteo Humidity',
        line: { color: '#06d6a0', width: 1.5, dash: 'dash' },
        marker: { size: 6, symbol: 'x' },
        type: 'scatter'
      });
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.ml_pred_humidity),
        mode: 'lines+markers',
        name: 'ML Predicted Humidity',
        line: { color: '#9b5de5', width: 3 },
        marker: { size: 7, symbol: 'square' },
        type: 'scatter'
      });
      // History Soil Moisture
      traces.push({
        x: histX,
        y: hist.map((d: any) => d.soil_moisture),
        mode: 'lines+markers',
        name: 'History Soil Moisture',
        line: { color: '#fee440', width: 2 },
        marker: { size: 5 },
        type: 'scatter',
        yaxis: 'y2'
      });
      // ML Soil Moisture
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.ml_pred_soil_moisture),
        mode: 'lines+markers',
        name: 'ML Predicted Soil Moisture',
        line: { color: '#00f5d4', width: 3 },
        marker: { size: 6, symbol: 'square' },
        type: 'scatter',
        yaxis: 'y2'
      });
    } else if (type === 'precipitation') {
      traces.push({
        x: histX,
        y: hist.map((d: any) => d.precipitation),
        mode: 'lines+markers',
        name: 'History Precipitation',
        line: { color: '#3a86c8', width: 2.5 },
        marker: { size: 6 },
        type: 'scatter'
      });
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.precipitation),
        mode: 'lines+markers',
        name: 'Open-Meteo Precipitation',
        line: { color: '#06d6a0', width: 1.5, dash: 'dash' },
        marker: { size: 6, symbol: 'x' },
        type: 'scatter'
      });
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.ml_pred_precipitation),
        mode: 'lines+markers',
        name: 'ML Predicted Precipitation',
        line: { color: '#00f5d4', width: 3 },
        marker: { size: 7, symbol: 'square' },
        type: 'scatter'
      });
      // History Snowfall
      traces.push({
        x: histX,
        y: hist.map((d: any) => d.snowfall),
        mode: 'lines+markers',
        name: 'History Snowfall',
        line: { color: '#a2d2ff', width: 2 },
        marker: { size: 5 },
        type: 'scatter',
        yaxis: 'y2'
      });
      // ML Snowfall
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.ml_pred_snowfall),
        mode: 'lines+markers',
        name: 'ML Predicted Snowfall',
        line: { color: '#f15bb5', width: 3 },
        marker: { size: 6, symbol: 'square' },
        type: 'scatter',
        yaxis: 'y2'
      });
    } else if (type === 'wind_radiation') {
      // Wind Speed on yaxis1
      traces.push({
        x: histX,
        y: hist.map((d: any) => d.wind_speed),
        mode: 'lines+markers',
        name: 'History Wind Speed',
        line: { color: '#3a86c8', width: 2.5 },
        marker: { size: 6 },
        type: 'scatter',
        yaxis: 'y'
      });
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.wind_speed),
        mode: 'lines+markers',
        name: 'Open-Meteo Wind Speed',
        line: { color: '#06d6a0', width: 1.5, dash: 'dash' },
        marker: { size: 6, symbol: 'x' },
        type: 'scatter',
        yaxis: 'y'
      });
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.ml_pred_wind_speed),
        mode: 'lines+markers',
        name: 'ML Predicted Wind Speed',
        line: { color: '#fee440', width: 3 },
        marker: { size: 7, symbol: 'square' },
        type: 'scatter',
        yaxis: 'y'
      });
      // Wind Gusts
      traces.push({
        x: histX,
        y: hist.map((d: any) => d.wind_gusts),
        mode: 'lines+markers',
        name: 'History Wind Gusts',
        line: { color: '#ff006e', width: 2, dash: 'dot' },
        marker: { size: 5 },
        type: 'scatter',
        yaxis: 'y'
      });
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.ml_pred_wind_gusts),
        mode: 'lines+markers',
        name: 'ML Predicted Wind Gusts',
        line: { color: '#00f5d4', width: 3, dash: 'dot' },
        marker: { size: 6, symbol: 'diamond' },
        type: 'scatter',
        yaxis: 'y'
      });

      // Radiation on yaxis2
      traces.push({
        x: histX,
        y: hist.map((d: any) => d.shortwave_radiation),
        mode: 'lines+markers',
        name: 'History Radiation',
        line: { color: '#a2d2ff', width: 1, dash: 'dot' },
        marker: { size: 4 },
        type: 'scatter',
        yaxis: 'y2',
        opacity: 0.7
      });
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.shortwave_radiation),
        mode: 'lines+markers',
        name: 'Open-Meteo Radiation',
        line: { color: '#00bbf9', width: 1, dash: 'dot' },
        marker: { size: 4, symbol: 'x' },
        type: 'scatter',
        yaxis: 'y2',
        opacity: 0.7
      });
      traces.push({
        x: predX,
        y: pred.map((d: any) => d.ml_pred_shortwave_radiation),
        mode: 'lines+markers',
        name: 'ML Predicted Radiation',
        line: { color: '#f15bb5', width: 2 },
        marker: { size: 6, symbol: 'square' },
        type: 'scatter',
        yaxis: 'y2'
      });
    }
    
    return traces;
  };

  // Map type to human-readable titles and icons (declared before timeline useEffect)
  const getFieldInfo = () => {
    switch (type) {
      case 'temperature':
        return {
          title: 'Temperature Envelope',
          unit: '°C',
          description:
            'Analysis of daily mean, maximum, and minimum temperatures comparing standard models and the PyTorch LSTM neural network predictions.',
          icon: (
            <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>
          ),
        };
      case 'humidity':
        return {
          title: 'Relative Humidity',
          unit: '%',
          description:
            'Evaluation of relative atmospheric humidity. Comparing the physical model predictions against the LSTM pre-trained boundary humidity outputs.',
          icon: (
            <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/><path d="M2 12h20"/></svg>
          ),
        };
      case 'precipitation':
        return {
          title: 'Precipitation Forecast',
          unit: 'mm',
          description:
            'Comparison of total daily precipitation projectives (rainfall/snowmelt) between physical numerical modeling and deep learning predictions.',
          icon: (
            <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M20 17.58A5 5 0 0 0 18 8h-1.26A8 8 0 1 0 4 16.25"/><path d="M8 16v.01"/><path d="M8 20v.01"/><path d="M12 18v.01"/><path d="M12 22v.01"/><path d="M16 16v.01"/><path d="M16 20v.01"/></svg>
          ),
        };
      case 'wind_radiation':
        return {
          title: 'Wind Speed & Solar Radiation',
          unit: '',
          description:
            'Combined analysis of daily maximum wind speed (km/h) and total shortwave solar radiation (MJ/m²) on a dual-axis timeline chart.',
          icon: (
            <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M9.59 4.59A2 2 0 1 1 11 8H2"/><path d="M12.59 19.41A2 2 0 1 0 14 16H2"/><path d="M15.83 8.24a2.5 2.5 0 1 1 2.33 3.76H2"/></svg>
          ),
        };
    }
  };

  const info = getFieldInfo();

  // Render main timeline chart inside modal
  useEffect(() => {
    if (isOverlayOpen && chartRef.current && plotlyLoaded) {
      const Plotly = (window as any).Plotly;
      const traces = getPlotlyTraces();
      
      const titleName = type === 'wind_radiation' ? 'Wind & Solar Radiation' : info.title;
      const layout = {
        title: { text: `Interactive ${titleName} Timeline (Click & Drag to Zoom)`, font: { size: 14, color: '#f8f9fa' } },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(15,23,42,0.4)',
        font: { color: '#f8f9fa', family: 'Inter, system-ui, sans-serif' },
        margin: { t: 60, r: (type === 'wind_radiation' || type === 'humidity' || type === 'precipitation') ? 60 : 40, l: 60, b: 60 },
        hovermode: 'closest',
        xaxis: {
          gridcolor: '#333344',
          linecolor: '#555566',
          zerolinecolor: '#555566'
        },
        yaxis: {
          gridcolor: '#333344',
          linecolor: '#555566',
          zerolinecolor: '#555566',
          type: scaleType,
          title: type === 'wind_radiation' ? 'Wind Speed (km/h)' : (info.unit ? `${info.title} (${info.unit})` : info.title)
        },
        legend: {
          orientation: 'h',
          yanchor: 'bottom',
          y: -0.22,
          xanchor: 'center',
          x: 0.5,
          bgcolor: 'rgba(10, 15, 30, 0.6)',
          bordercolor: 'rgba(255, 255, 255, 0.1)',
          borderwidth: 1
        }
      } as any;

      if (type === 'wind_radiation') {
        layout.yaxis2 = {
          title: 'Solar Radiation (MJ/m²)',
          overlaying: 'y',
          side: 'right',
          gridcolor: 'rgba(0,0,0,0)',
          linecolor: '#555566',
          type: scaleType
        };
      } else if (type === 'humidity') {
        layout.yaxis2 = {
          title: 'Soil Moisture (m³/m³)',
          overlaying: 'y',
          side: 'right',
          gridcolor: 'rgba(0,0,0,0)',
          linecolor: '#555566',
          type: scaleType,
          range: [0, 1]
        };
      } else if (type === 'precipitation') {
        layout.yaxis2 = {
          title: 'Snowfall (cm)',
          overlaying: 'y',
          side: 'right',
          gridcolor: 'rgba(0,0,0,0)',
          linecolor: '#555566',
          type: scaleType
        };
      }

      const config = { responsive: true, displaylogo: false };
      Plotly.newPlot(chartRef.current, traces, layout, config);
    }
  }, [isOverlayOpen, scaleType, plotlyLoaded, type]);

  // Compute Heatmap trace and layout (Task 2)
  const getHeatmapData = () => {
    const hist = forecastData?.ml?.history || [];
    const pred = forecastData?.ml?.predictions || [];
    const combined = [...hist, ...pred];
    
    const variables = [
      { name: 'Mean Temp', key: 'temp_mean' },
      { name: 'Max Temp', key: 'temp_max' },
      { name: 'Min Temp', key: 'temp_min' },
      { name: 'Humidity', key: 'humidity_mean' },
      { name: 'Precipitation', key: 'precipitation' },
      { name: 'Wind Speed', key: 'wind_speed' },
      { name: 'Solar Rad', key: 'shortwave_radiation' },
      { name: 'Dew Point', key: 'dew_point' },
      { name: 'Snowfall', key: 'snowfall' },
      { name: 'Wind Gusts', key: 'wind_gusts' },
      { name: 'Soil Temp', key: 'soil_temp' },
      { name: 'Soil Moisture', key: 'soil_moisture' }
    ];
    
    const n = variables.length;
    const z: number[][] = [];
    
    for (let i = 0; i < n; i++) {
      const row: number[] = [];
      const varA = variables[i];
      
      for (let j = 0; j < n; j++) {
        const varB = variables[j];
        
        // filter data so we only use indices where both values exist and are numeric
        const validPairs = combined.filter((d: any) => 
          d[varA.key] !== undefined && d[varA.key] !== null && !isNaN(Number(d[varA.key])) && 
          d[varB.key] !== undefined && d[varB.key] !== null && !isNaN(Number(d[varB.key]))
        );
        
        const x = validPairs.map((d: any) => Number(d[varA.key]));
        const y = validPairs.map((d: any) => Number(d[varB.key]));
        
        row.push(Number(calculateCorrelation(x, y).toFixed(2)));
      }
      z.push(row);
    }
    
    return {
      data: [{
        z,
        x: variables.map(v => v.name),
        y: variables.map(v => v.name),
        type: 'heatmap',
        colorscale: [
          [0, '#3a86c8'],
          [0.5, '#1e1e24'],
          [1, '#ff006e']
        ],
        showscale: true,
        zmin: -1,
        zmax: 1
      }],
      layout: {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { color: '#f8f9fa', family: 'Inter, system-ui, sans-serif', size: 10 },
        margin: { t: 20, r: 10, l: 110, b: 90 },
        xaxis: { gridcolor: 'rgba(0,0,0,0)', tickangle: -30 },
        yaxis: { gridcolor: 'rgba(0,0,0,0)' }
      }
    };
  };

  // Compute 3D Phase Space Trajectory data (Task 2)
  const get3DPlotData = () => {
    const hist = forecastData?.ml?.history || [];
    const pred = forecastData?.ml?.predictions || [];
    const combined = [...hist, ...pred];
    
    const temps = combined.map((d: any) => Number(d.temp_mean || 0));
    const humidities = combined.map((d: any) => Number(d.humidity_mean || 0));
    const radiations = combined.map((d: any) => Number(d.shortwave_radiation || 0));
    const textLabels = combined.map((d: any) => `${d.date}: ${Number(d.temp_mean || 0).toFixed(1)}°C, ${Number(d.humidity_mean || 0).toFixed(0)}%, ${Number(d.shortwave_radiation || 0).toFixed(1)} MJ/m²`);
    
    const indices = combined.map((_, i) => i);
    
    return {
      data: [{
        x: temps,
        y: humidities,
        z: radiations,
        text: textLabels,
        mode: 'lines+markers',
        type: 'scatter3d',
        marker: {
          size: 5,
          color: indices,
          colorscale: 'Viridis',
          opacity: 0.8
        },
        line: {
          color: '#00f5d4',
          width: 2.5
        },
        name: 'Weather Path'
      }],
      layout: {
        paper_bgcolor: 'rgba(0,0,0,0)',
        font: { color: '#f8f9fa', family: 'Inter, system-ui, sans-serif' },
        margin: { t: 0, r: 0, l: 0, b: 0 },
        scene: {
          xaxis: { title: 'Temp (°C)', gridcolor: '#444455', backgroundcolor: 'rgba(15,23,42,0.5)', showbackground: true },
          yaxis: { title: 'Humidity (%)', gridcolor: '#444455', backgroundcolor: 'rgba(15,23,42,0.5)', showbackground: true },
          zaxis: { title: 'Solar Rad (MJ/m²)', gridcolor: '#444455', backgroundcolor: 'rgba(15,23,42,0.5)', showbackground: true }
        }
      }
    };
  };

  // Render advanced heatmap and 3D plots automatically on mount of the detail view
  useEffect(() => {
    if (heatmapRef.current && plotlyLoaded) {
      const Plotly = (window as any).Plotly;
      const { data, layout } = getHeatmapData();
      Plotly.newPlot(heatmapRef.current, data, layout, { responsive: true, displaylogo: false });
    }
  }, [plotlyLoaded, forecastData]);

  useEffect(() => {
    if (plot3dRef.current && plotlyLoaded) {
      const Plotly = (window as any).Plotly;
      const { data, layout } = get3DPlotData();
      Plotly.newPlot(plot3dRef.current, data, layout, { responsive: true, displaylogo: false });
    }
  }, [plotlyLoaded, forecastData]);

  // Compute correlation bullets dynamically for NLG interpretations
  const getDynamicInterpretations = () => {
    const hist = forecastData?.ml?.history || [];
    const pred = forecastData?.ml?.predictions || [];
    const combined = [...hist, ...pred];
    
    const temps = combined.map((d: any) => Number(d.temp_mean)).filter(v => !isNaN(v));
    const humidities = combined.map((d: any) => Number(d.humidity_mean)).filter(v => !isNaN(v));
    const radiations = combined.map((d: any) => Number(d.shortwave_radiation || 0)).filter(v => !isNaN(v));
    const soilMoistures = combined.map((d: any) => Number(d.soil_moisture)).filter(v => !isNaN(v));
    const windGusts = combined.map((d: any) => Number(d.wind_gusts)).filter(v => !isNaN(v));
    
    const tempHum = calculateCorrelation(temps, humidities);
    const tempRad = calculateCorrelation(temps, radiations);
    const humRad = calculateCorrelation(humidities, radiations);
    const tempSoilMoist = calculateCorrelation(temps, soilMoistures);
    
    const bullets: string[] = [];
    
    if (tempHum < -0.4) {
      bullets.push(`Strong inverse correlation (${tempHum.toFixed(2)}) between Temperature and Humidity: As temperatures rise, relative humidity drops significantly. This indicates a dry-heating environment where moisture content is quickly dissipated.`);
    } else if (tempHum > 0.4) {
      bullets.push(`Positive correlation (${tempHum.toFixed(2)}) between Temperature and Humidity: High temperatures are accompanied by high humidity. This is typical of subtropical air masses or maritime moisture traps, which amplify heat stress index.`);
    } else {
      bullets.push(`Weak correlation (${tempHum.toFixed(2)}) between Temperature and Humidity: The temperature and relative humidity levels operate relatively independently this week due to shifting air masses.`);
    }
    
    if (tempRad > 0.4) {
      bullets.push(`Strong correlation (${tempRad.toFixed(2)}) between Solar Radiation and Temperature: Solar heating is the primary driver of ambient temperature at this time. Clear skies allow high daytime insolation, raising mean temperatures.`);
    }
    
    if (humRad < -0.4) {
      bullets.push(`Negative correlation (${humRad.toFixed(2)}) between Humidity and Solar Radiation: Higher cloud cover (blocking solar radiation) corresponds to elevated relative humidity near the surface.`);
    }

    if (tempSoilMoist < -0.3) {
      bullets.push(`Inverse correlation (${tempSoilMoist.toFixed(2)}) between Temperature and Soil Moisture: Higher ambient temperatures accelerate soil water evaporation, driving down topsoil moisture availability.`);
    }

    // Dew point condensation risk
    const tempDewDiffs = combined.map((d: any) => Number(d.temp_mean - d.dew_point)).filter(v => !isNaN(v));
    const minDiff = tempDewDiffs.length > 0 ? Math.min(...tempDewDiffs) : 100;
    if (minDiff <= 2.0) {
      bullets.push(`High Dew Condensation Risk: The minimum difference between temperature and dew point is only ${minDiff.toFixed(1)}°C, indicating highly saturated surface conditions prone to mist, fog, or dew formation.`);
    }

    // Wind gust hazard
    const maxGust = windGusts.length > 0 ? Math.max(...windGusts) : 0;
    if (maxGust > 40) {
      bullets.push(`Elevated Gust Hazard Warning: Peak wind gusts are projected to reach ${maxGust.toFixed(1)} km/h. Wind gusts above 40 km/h pose potential risk of structural crop damage and increased soil erosion.`);
    }
    
    return bullets;
  };

  const mlData = forecastData?.ml?.predictions || [];

  const formatDate = (dateStr: string) => {
    const date = new Date(dateStr);
    const day = date.toLocaleDateString(undefined, { weekday: 'long' });
    const dateLabel = date.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
    return { day, dateLabel };
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      {/* Navigation and Title */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
        <button
          onClick={onBack}
          className="search-btn"
          style={{
            padding: '0.6rem 1.2rem',
            background: 'rgba(255,255,255,0.05)',
            border: '1px solid var(--card-border)',
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
            color: 'var(--text-primary)',
          }}
        >
          <svg
            xmlns="http://www.w3.org/2000/svg"
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="m15 18-6-6 6-6" />
          </svg>
          Back to Dashboard
        </button>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <span style={{ color: 'var(--primary)' }}>{info.icon}</span>
          <h2 style={{ fontSize: '1.5rem', fontWeight: 700, margin: 0 }}>
            {info.title} Details: {city}
          </h2>
        </div>
      </div>

      <div className="main-grid" style={{ gap: '2rem' }}>
        {/* Left Column: Visuals & Granular Table */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
          
          {/* Detailed Chart Image Card */}
          <div className="glass-panel dashboard-card" style={{ position: 'relative' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '1.25rem' }}>
              <div>
                <h3 className="card-title">Forecast Timeline Visualisation</h3>
                <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
                  {info.description}
                </p>
              </div>
              {plotlyLoaded && (
                <button
                  className="search-btn"
                  onClick={() => setIsOverlayOpen(true)}
                  style={{
                    padding: '0.5rem 1rem',
                    fontSize: '0.8rem',
                    background: 'var(--primary)',
                    color: 'white',
                    border: 'none',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.4rem',
                    cursor: 'pointer',
                    boxShadow: '0 4px 12px rgba(255, 0, 110, 0.3)'
                  }}
                >
                  <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M15 3h6v6"/><path d="M9 21H3v-6"/><path d="M21 3l-7 7"/><path d="M3 21l7-7"/></svg>
                  Interactive View (iplot)
                </button>
              )}
            </div>

            <div
              className="chart-img-container"
              onClick={() => setIsOverlayOpen(true)}
              title="Click to open interactive graph overlay (similar to iplot)"
              style={{
                marginTop: '1rem',
                borderRadius: '12px',
                overflow: 'hidden',
                background: 'rgba(0,0,0,0.2)',
                border: '1px solid rgba(255,255,255,0.05)',
                cursor: 'pointer',
                position: 'relative'
              }}
            >
              <img
                src={`${backendUrl}/api/weather/chart?latitude=${latitude}&longitude=${longitude}&type=${type}&t=${chartToken}`}
                className="chart-img"
                style={{ width: '100%', display: 'block', borderRadius: '12px' }}
                alt={`${info.title} Graph`}
              />
              <div style={{
                position: 'absolute',
                bottom: '10px',
                right: '10px',
                backgroundColor: 'rgba(15,23,42,0.85)',
                padding: '0.3rem 0.6rem',
                borderRadius: '6px',
                fontSize: '0.75rem',
                color: 'var(--text-secondary)',
                border: '1px solid rgba(255,255,255,0.05)',
                display: 'flex',
                alignItems: 'center',
                gap: '0.25rem'
              }}>
                <svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
                Click to interact & zoom
              </div>
            </div>
          </div>

          {/* Granular Table Card */}
          <div className="glass-panel dashboard-card">
            <h3 className="card-title">7-Day Granular Comparison Table</h3>
            <div className="table-container">
              <table className="forecast-table">
                <thead>
                  {type === 'wind_radiation' ? (
                    <tr>
                      <th>Day</th>
                      <th>API Wind Speed</th>
                      <th>ML Wind Speed</th>
                      <th>API Radiation</th>
                      <th>ML Radiation</th>
                    </tr>
                  ) : (
                    <tr>
                      <th>Day</th>
                      <th>Physical API Forecast</th>
                      <th>ML Predicted Forecast</th>
                      <th>Model Variance</th>
                    </tr>
                  )}
                </thead>
                <tbody>
                  {mlData.map((item: any, idx: number) => {
                    const dateInfo = formatDate(item.date);
                    if (type === 'wind_radiation') {
                      return (
                        <tr key={idx}>
                          <td className="forecast-date">
                            <div>{dateInfo.day}</div>
                            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{dateInfo.dateLabel}</div>
                          </td>
                          <td>{(item.wind_speed || 0).toFixed(1)} km/h</td>
                          <td><strong>{(item.ml_pred_wind_speed || 0).toFixed(1)} km/h</strong></td>
                          <td>{(item.shortwave_radiation || 0).toFixed(1)} MJ/m²</td>
                          <td><strong>{(item.ml_pred_shortwave_radiation || 0).toFixed(1)} MJ/m²</strong></td>
                        </tr>
                      );
                    } else {
                      let apiVal = 0;
                      let mlVal = 0;
                      const unitSuffix = info.unit;

                      if (type === 'temperature') {
                        apiVal = item.temp_mean;
                        mlVal = item.ml_pred;
                      } else if (type === 'humidity') {
                        apiVal = item.humidity_mean;
                        mlVal = item.ml_pred_humidity;
                      } else if (type === 'precipitation') {
                        apiVal = item.precipitation;
                        mlVal = item.ml_pred_precipitation;
                      }

                      const diff = mlVal - apiVal;
                      const diffClass = diff > 0.1 ? 'warmer' : diff < -0.1 ? 'cooler' : 'same';
                      const sign = diff > 0 ? '+' : '';

                      return (
                        <tr key={idx}>
                          <td className="forecast-date">
                            <div>{dateInfo.day}</div>
                            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{dateInfo.dateLabel}</div>
                          </td>
                          <td>
                            <strong>{apiVal.toFixed(1)}{unitSuffix}</strong>
                            {type === 'temperature' && (
                              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                                ({item.temp_min.toFixed(1)}°C - {item.temp_max.toFixed(1)}°C)
                              </div>
                            )}
                          </td>
                          <td>
                            <strong>{mlVal.toFixed(1)}{unitSuffix}</strong>
                            {type === 'temperature' && (
                              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                                ({item.ml_pred_min.toFixed(1)}°C - {item.ml_pred_max.toFixed(1)}°C)
                              </div>
                            )}
                          </td>
                          <td className={`forecast-diff ${diffClass}`}>
                            {sign}{diff.toFixed(1)}{unitSuffix} {diff > 0.1 ? '↑' : diff < -0.1 ? '↓' : '•'}
                          </td>
                        </tr>
                      );
                    }
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Right Column: AI Insights & Expert Advice */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
          <div className="glass-panel dashboard-card" style={{ height: '100%', minHeight: '400px' }}>
            <h3 className="card-title" style={{ color: 'var(--primary)', borderBottom: '1px solid rgba(255,255,255,0.05)', paddingBottom: '0.75rem' }}>
              <svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 2v20"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>
              Neural LLM Insights
            </h3>

            {loading && (
              <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '300px', gap: '1rem' }}>
                <div className="spinner"></div>
                <span style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>Deploying open LLM model to generate relatable insights...</span>
              </div>
            )}

            {error && (
              <div style={{ padding: '2rem', textAlign: 'center', color: '#ff5c5c', display: 'flex', flexDirection: 'column', gap: '1rem', justifyContent: 'center', height: '300px' }}>
                <svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{ margin: '0 auto' }}><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
                <p>{error}</p>
              </div>
            )}

            {!loading && !error && insights && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem', marginTop: '1rem' }}>
                {/* Summary narrative */}
                <div>
                  <h4 style={{ color: 'var(--text-primary)', fontSize: '1rem', fontWeight: 600, marginBottom: '0.5rem' }}>NLG Weather Narrative</h4>
                  <p style={{ color: 'var(--text-secondary)', lineHeight: 1.6, fontSize: '0.95rem' }}>
                    {insights.summary}
                  </p>
                </div>

                {/* Highlights */}
                {insights.highlights && insights.highlights.length > 0 && (
                  <div>
                    <h4 style={{ color: 'var(--text-primary)', fontSize: '1rem', fontWeight: 600, marginBottom: '0.5rem' }}>Key Highlights</h4>
                    <ul style={{ paddingLeft: '1.25rem', color: 'var(--text-secondary)', lineHeight: 1.5, fontSize: '0.9rem', display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
                      {insights.highlights.map((hl: string, index: number) => (
                        <li key={index}>{hl}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {/* Recommendations */}
                {insights.recommendations && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem', borderTop: '1px solid rgba(255,255,255,0.05)', paddingTop: '1.25rem' }}>
                    <h4 style={{ color: 'var(--text-primary)', fontSize: '1rem', fontWeight: 600, marginBottom: '0.25rem' }}>Actionable Recommendations</h4>

                    {insights.recommendations.clothing && insights.recommendations.clothing.length > 0 && (
                      <div>
                        <strong style={{ fontSize: '0.85rem', color: 'var(--primary)' }}>👕 Clothing & Apparel:</strong>
                        <ul style={{ paddingLeft: '1.25rem', color: 'var(--text-secondary)', fontSize: '0.85rem', marginTop: '0.25rem' }}>
                          {insights.recommendations.clothing.map((item: string, idx: number) => (
                            <li key={idx}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {insights.recommendations.activities && insights.recommendations.activities.length > 0 && (
                      <div>
                        <strong style={{ fontSize: '0.85rem', color: 'var(--primary)' }}>🏃 Outdoor & Indoor Activities:</strong>
                        <ul style={{ paddingLeft: '1.25rem', color: 'var(--text-secondary)', fontSize: '0.85rem', marginTop: '0.25rem' }}>
                          {insights.recommendations.activities.map((item: string, idx: number) => (
                            <li key={idx}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {insights.recommendations.travel && insights.recommendations.travel.length > 0 && (
                      <div>
                        <strong style={{ fontSize: '0.85rem', color: 'var(--primary)' }}>🚗 Travel & Commuting advice:</strong>
                        <ul style={{ paddingLeft: '1.25rem', color: 'var(--text-secondary)', fontSize: '0.85rem', marginTop: '0.25rem' }}>
                          {insights.recommendations.travel.map((item: string, idx: number) => (
                            <li key={idx}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {insights.recommendations.custom_advice && insights.recommendations.custom_advice.length > 0 && (
                      <div>
                        <strong style={{ fontSize: '0.85rem', color: 'var(--primary)' }}>💡 Sector Warnings (Energy & Agriculture):</strong>
                        <ul style={{ paddingLeft: '1.25rem', color: 'var(--text-secondary)', fontSize: '0.85rem', marginTop: '0.25rem' }}>
                          {insights.recommendations.custom_advice.map((item: string, idx: number) => (
                            <li key={idx}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Advanced Analysis Grid (Task 2) */}
      {plotlyLoaded && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem', marginTop: '1rem', borderTop: '1px solid rgba(255,255,255,0.08)', paddingTop: '2rem' }}>
          <div>
            <h3 style={{ fontSize: '1.3rem', fontWeight: 700, margin: 0, color: '#00f5d4', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 2v20"/><path d="m4.93 10.93 14.14 0"/><path d="m4.93 14.93 14.14 0"/><path d="m14 3 6 6-6 6"/></svg>
              Advanced Weather System Analytics (21-Day Period)
            </h3>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', marginTop: '0.25rem' }}>
              Statistical correlations and multi-dimensional state space projections using both WMO historical records and LSTM predictions.
            </p>
          </div>

          <div className="main-grid" style={{ gap: '2rem' }}>
            {/* Correlation Heatmap */}
            <div className="glass-panel dashboard-card" style={{ flex: 1, minWidth: '320px' }}>
              <h4 className="card-title" style={{ color: 'var(--text-primary)', fontSize: '1rem', fontWeight: 600, marginBottom: '1rem' }}>
                Weather Variable Correlation Matrix
              </h4>
              <div ref={heatmapRef} style={{ width: '100%', height: '340px' }}></div>
              <div style={{ borderTop: '1px solid rgba(255,255,255,0.05)', paddingTop: '1rem', marginTop: '1rem' }}>
                <strong style={{ fontSize: '0.85rem', color: '#ff006e' }}>📈 Correlation Interpretations:</strong>
                <ul style={{ paddingLeft: '1.25rem', color: 'var(--text-secondary)', fontSize: '0.8rem', marginTop: '0.4rem', display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
                  {getDynamicInterpretations().map((bullet, idx) => (
                    <li key={idx}>{bullet}</li>
                  ))}
                </ul>
              </div>
            </div>

            {/* 3D State Space Path */}
            <div className="glass-panel dashboard-card" style={{ flex: 1, minWidth: '320px' }}>
              <h4 className="card-title" style={{ color: 'var(--text-primary)', fontSize: '1rem', fontWeight: 600, marginBottom: '1rem' }}>
                3D State Space Phase Trajectory
              </h4>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.8rem', marginBottom: '0.5rem' }}>
                Interactive 3D plot mapping Temperature (X) vs. Relative Humidity (Y) vs. Solar Radiation (Z) chronologically. Click & hold to rotate.
              </p>
              <div ref={plot3dRef} style={{ width: '100%', height: '340px' }}></div>
              <div style={{ borderTop: '1px solid rgba(255,255,255,0.05)', paddingTop: '1rem', marginTop: '1rem' }}>
                <strong style={{ fontSize: '0.85rem', color: '#00f5d4' }}>🌀 Meteorological Phase Interpretation:</strong>
                <p style={{ color: 'var(--text-secondary)', fontSize: '0.8rem', marginTop: '0.4rem', lineHeight: '1.4' }}>
                  The 3D state space trajectory illustrates the sequential state path of the local microclimate. Looping or circular clusters indicate strong, repetitive diurnal cycles (standard clear/sunny summer days). Shifting linear paths represent weather transitions driven by passing pressure fronts, warm/cold advection, or active precipitative storms.
                </p>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Plotly Timeline Interactive Overlay Modal (Task 1) */}
      {isOverlayOpen && plotlyLoaded && (
        <div style={{
          position: 'fixed',
          top: 0,
          left: 0,
          right: 0,
          bottom: 0,
          backgroundColor: 'rgba(10, 15, 30, 0.88)',
          backdropFilter: 'blur(12px)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          zIndex: 9999,
          padding: '1.5rem'
        }}
        onClick={() => setIsOverlayOpen(false)}
        >
          <div style={{
            width: '100%',
            maxWidth: '1000px',
            backgroundColor: 'rgba(20, 26, 46, 0.96)',
            border: '1px solid rgba(255, 255, 255, 0.1)',
            borderRadius: '16px',
            boxShadow: '0 25px 50px -12px rgba(0, 0, 0, 0.8)',
            padding: '2rem',
            position: 'relative',
            display: 'flex',
            flexDirection: 'column',
            gap: '1.5rem'
          }}
          onClick={(e) => e.stopPropagation()}
          >
            {/* Modal Header */}
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div>
                <h3 style={{ margin: 0, fontSize: '1.25rem', fontWeight: 700, color: 'white' }}>
                  {info.title} Interactive Analysis (iplot)
                </h3>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  Location: {city} • Coords: ({latitude.toFixed(3)}, {longitude.toFixed(3)})
                </span>
              </div>
              
              <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                {/* Scale Selectors */}
                <div style={{ display: 'flex', background: 'rgba(255,255,255,0.05)', borderRadius: '8px', padding: '0.2rem', border: '1px solid rgba(255,255,255,0.05)' }}>
                  <button
                    onClick={() => setScaleType('linear')}
                    style={{
                      padding: '0.3rem 0.75rem',
                      fontSize: '0.75rem',
                      borderRadius: '6px',
                      border: 'none',
                      background: scaleType === 'linear' ? 'var(--primary)' : 'transparent',
                      color: 'white',
                      cursor: 'pointer',
                      transition: 'all 0.2s'
                    }}
                  >
                    Linear
                  </button>
                  <button
                    onClick={() => setScaleType('log')}
                    style={{
                      padding: '0.3rem 0.75rem',
                      fontSize: '0.75rem',
                      borderRadius: '6px',
                      border: 'none',
                      background: scaleType === 'log' ? 'var(--primary)' : 'transparent',
                      color: 'white',
                      cursor: 'pointer',
                      transition: 'all 0.2s'
                    }}
                  >
                    Logarithmic
                  </button>
                </div>

                {/* Close Button */}
                <button
                  onClick={() => setIsOverlayOpen(false)}
                  style={{
                    background: 'rgba(255, 255, 255, 0.05)',
                    border: '1px solid rgba(255, 255, 255, 0.1)',
                    color: 'white',
                    width: '32px',
                    height: '32px',
                    borderRadius: '50%',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    cursor: 'pointer',
                    fontSize: '1rem',
                    transition: 'background-color 0.2s'
                  }}
                  onMouseEnter={(e) => e.currentTarget.style.backgroundColor = 'rgba(255, 255, 255, 0.1)'}
                  onMouseLeave={(e) => e.currentTarget.style.backgroundColor = 'rgba(255, 255, 255, 0.05)'}
                >
                  ✕
                </button>
              </div>
            </div>

            {/* Plot Container */}
            <div ref={chartRef} style={{ width: '100%', height: '480px' }}></div>

            {/* Modal Footer Controls */}
            <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', borderTop: '1px solid rgba(255,255,255,0.05)', paddingTop: '1rem', display: 'flex', justifyContent: 'space-between' }}>
              <span>💡 Double-click inside graph to reset zoom. Click on legend items to toggle individual data lines.</span>
              <span>Supported by Plotly Engine</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
