import 'leaflet/dist/leaflet.css';
import React, { useState, useEffect } from 'react';
import Papa from 'papaparse';
import MapView from './components/MapView';
import RouteInfo from './components/RouteInfo';
import './App.css';

function App() {
  const [routes, setRoutes] = useState([]);
  const [selectedRoute, setSelectedRoute] = useState(null);

  useEffect(() => {
    const fetchRoutes = async () => {
      const response = await fetch('/merged_routes_with_latlon.csv');
      const reader = response.body.getReader();
      const result = await reader.read();
      const decoder = new TextDecoder('utf-8');
      const csv = decoder.decode(result.value);

      Papa.parse(csv, {
        header: true,
        complete: (results) => {
          setRoutes(results.data);
        },
      });
    };

    fetchRoutes();
  }, []);

  const handleRouteChange = (event) => {
    const routeId = event.target.value;
    const route = routes.find((r) => r.route_id === routeId);
    setSelectedRoute(route);
  };

  return (
    <div className="App">
      <header className="dashboard-header">
        <h1>Delhi Bus Routes Dashboard</h1>
        <p className="subtitle">Real-time route analytics and predictions</p>
      </header>

      <div className="dashboard-grid">
        <div className="bento-controls">
          <label htmlFor="route-select">Select Route</label>
          <select id="route-select" onChange={handleRouteChange}>
            <option value="">Choose a route...</option>
            {routes.map((route) => (
              <option key={route.route_id} value={route.route_id}>
                {route.start_stop} → {route.end_stop}
              </option>
            ))}
          </select>
        </div>

        <div className="bento-map">
          <MapView route={selectedRoute} />
        </div>

        <div className="bento-metrics">
          <RouteInfo route={selectedRoute} />
        </div>
      </div>
    </div>
  );
}

export default App;