import React, { useState, useEffect } from 'react';
import { MapContainer, TileLayer, Marker, Popup, Polyline, Tooltip, useMap } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';
import L from 'leaflet';
import polyline from '@mapbox/polyline';

// Custom blue icon
const blueIcon = new L.Icon({
  iconUrl: 'https://raw.githubusercontent.com/pointhi/leaflet-color-markers/master/img/marker-icon-2x-blue.png',
  shadowUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/0.7.7/images/marker-shadow.png',
  iconSize: [25, 41],
  iconAnchor: [12, 41],
  popupAnchor: [1, -34],
  shadowSize: [41, 41]
});

// Custom red icon
const redIcon = new L.Icon({
  iconUrl: 'https://raw.githubusercontent.com/pointhi/leaflet-color-markers/master/img/marker-icon-2x-red.png',
  shadowUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/0.7.7/images/marker-shadow.png',
  iconSize: [25, 41],
  iconAnchor: [12, 41],
  popupAnchor: [1, -34],
  shadowSize: [41, 41]
});

// Component to handle map bounds
function MapBoundsHandler({ route, routeGeometry }) {
  const map = useMap();

  // Fix map size on mount
  useEffect(() => {
    const timer = setTimeout(() => {
      map.invalidateSize();
    }, 100);
    return () => clearTimeout(timer);
  }, [map]);

  useEffect(() => {
    if (route && routeGeometry && routeGeometry.length > 0) {
      // Create bounds from route geometry
      const bounds = L.latLngBounds(routeGeometry);
      // Fit map to bounds with padding
      map.fitBounds(bounds, {
        padding: [50, 50],
        maxZoom: 13,
        animate: true,
        duration: 0.5
      });
    } else if (!route) {
      // Reset to Delhi view when no route selected
      map.setView([28.6139, 77.2090], 11, { animate: true });
    }
  }, [route, routeGeometry, map]);

  return null;
}

function MapView({ route }) {
  const defaultPosition = [28.6139, 77.2090]; // Delhi coordinates
  const [routeGeometry, setRouteGeometry] = useState(null);

  useEffect(() => {
    if (route) {
      const fetchRoute = async () => {
        const response = await fetch(
          `http://router.project-osrm.org/route/v1/driving/${route.start_lon},${route.start_lat};${route.end_lon},${route.end_lat}?overview=full&geometries=polyline`
        );
        const data = await response.json();
        if (data.routes && data.routes.length > 0) {
          const decoded = polyline.decode(data.routes[0].geometry);
          setRouteGeometry(decoded);
        }
      };

      fetchRoute();
    } else {
      setRouteGeometry(null);
    }
  }, [route]);

  return (
    <MapContainer
      center={defaultPosition}
      zoom={11}
      style={{ height: '100%', width: '100%', borderRadius: '8px' }}
      zoomControl={true}
      scrollWheelZoom={true}
      whenReady={(map) => {
        setTimeout(() => {
          map.target.invalidateSize();
        }, 100);
      }}
    >
      <TileLayer
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
      />
      <MapBoundsHandler route={route} routeGeometry={routeGeometry} />
      {route && (
        <>
          <Marker position={[route.start_lat, route.start_lon]} icon={blueIcon}>
            <Popup>{route.start_stop}</Popup>
            <Tooltip permanent>{route.start_stop}</Tooltip>
          </Marker>
          <Marker position={[route.end_lat, route.end_lon]} icon={redIcon}>
            <Popup>{route.end_stop}</Popup>
            <Tooltip permanent>{route.end_stop}</Tooltip>
          </Marker>
          {routeGeometry && <Polyline positions={routeGeometry} color="#667eea" weight={4} />}
        </>
      )}
    </MapContainer>
  );
}

export default MapView;