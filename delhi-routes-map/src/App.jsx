import 'leaflet/dist/leaflet.css';
import React, { useState, useEffect } from 'react';
import Papa from 'papaparse';
import MapView from './components/MapView';
import RouteInfo from './components/RouteInfo';
import './App.css';

function App() {
  const [allData, setAllData] = useState([]);
  const [routes, setRoutes] = useState([]);
  const [hours, setHours] = useState([]);
  const [selectedRoute, setSelectedRoute] = useState(null);
  const [selectedHour, setSelectedHour] = useState(null);
  const [filteredRoute, setFilteredRoute] = useState(null);

  useEffect(() => {
    const fetchRoutes = async () => {
      const response = await fetch('/next_day_ridership_predictions_with_routes.csv');
      const reader = response.body.getReader();
      const result = await reader.read();
      const decoder = new TextDecoder('utf-8');
      const csv = decoder.decode(result.value);

      Papa.parse(csv, {
        header: true,
        complete: (results) => {
          const data = results.data.filter(row => row.route_id); // Filter out empty rows
          setAllData(data);

          // Get unique routes
          const uniqueRoutes = [...new Map(data.map(item => [
            item.route_id,
            {
              route_id: item.route_id,
              start_stop: item.start_stop,
              end_stop: item.end_stop
            }
          ])).values()];
          setRoutes(uniqueRoutes);
        },
      });
    };

    fetchRoutes();
  }, []);

  // Update available hours when route changes
  useEffect(() => {
    if (selectedRoute && allData.length > 0) {
      const routeData = allData.filter(r => r.route_id === selectedRoute);
      const uniqueHours = [...new Set(routeData.map(item => item.hour))].sort((a, b) => parseFloat(a) - parseFloat(b));
      setHours(uniqueHours);

      // Set default hour to first available
      if (uniqueHours.length > 0) {
        setSelectedHour(uniqueHours[0]);
      }
    } else {
      setHours([]);
      setSelectedHour(null);
    }
  }, [selectedRoute, allData]);

  // Update filtered route when selections change
  useEffect(() => {
    if (selectedRoute && selectedHour) {
      const filtered = allData.find(
        (r) => r.route_id === selectedRoute &&
               r.hour === selectedHour
      );
      setFilteredRoute(filtered || null);
    } else {
      setFilteredRoute(null);
    }
  }, [selectedRoute, selectedHour, allData]);

  const handleRouteChange = (event) => {
    setSelectedRoute(event.target.value);
  };

  const handleHourChange = (event) => {
    setSelectedHour(event.target.value);
  };

  return (
    <div className="App">
      <header className="dashboard-header">
        <h1>Delhi Bus Routes Dashboard</h1>
        <p className="subtitle">Real-time route analytics and predictions</p>
      </header>

      <div className="dashboard-grid">
        <div className="bento-controls">
          <div className="control-group">
            <label htmlFor="route-select">Select Route</label>
            <select id="route-select" onChange={handleRouteChange} value={selectedRoute || ''}>
              <option value="">Choose a route...</option>
              {routes.map((route) => (
                <option key={route.route_id} value={route.route_id}>
                  {route.start_stop} → {route.end_stop}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group">
            <label htmlFor="hour-select">Select Hour</label>
            <select
              id="hour-select"
              onChange={handleHourChange}
              value={selectedHour || ''}
              disabled={!selectedRoute || hours.length === 0}
            >
              {hours.length === 0 ? (
                <option value="">--</option>
              ) : (
                hours.map((hour) => (
                  <option key={hour} value={hour}>
                    {hour}:00
                  </option>
                ))
              )}
            </select>
          </div>
        </div>

        <div className="bento-map">
          <MapView route={filteredRoute} />
        </div>

        <div className="bento-metrics">
          <RouteInfo route={filteredRoute} />
        </div>
      </div>
    </div>
  );
}

export default App;