import React from 'react';
import './RouteInfo.css';
import { HiUsers } from 'react-icons/hi';
import { MdDirectionsBus } from 'react-icons/md';
import { TbRulerMeasure } from 'react-icons/tb';
import { IoStatsChart } from 'react-icons/io5';
import { FaTicketAlt, FaBus } from 'react-icons/fa';

function RouteInfo({ route }) {
  if (!route) {
    return (
      <div className="empty-state">
        <div className="empty-icon">
          <FaBus />
        </div>
        <p>Select a route to see details</p>
      </div>
    );
  }

  // Calculate distance between start and end points (Haversine formula)
  const calculateDistance = (lat1, lon1, lat2, lon2) => {
    const R = 6371; // Earth's radius in km
    const dLat = (lat2 - lat1) * Math.PI / 180;
    const dLon = (lon2 - lon1) * Math.PI / 180;
    const a =
      Math.sin(dLat/2) * Math.sin(dLat/2) +
      Math.cos(lat1 * Math.PI / 180) * Math.cos(lat2 * Math.PI / 180) *
      Math.sin(dLon/2) * Math.sin(dLon/2);
    const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1-a));
    return (R * c).toFixed(1);
  };

  // Calculate metrics
  const distance = calculateDistance(
    parseFloat(route.start_lat),
    parseFloat(route.start_lon),
    parseFloat(route.end_lat),
    parseFloat(route.end_lon)
  );

  const ridership = parseInt(route.predicted_ridership_next_hour);
  const busesNeeded = parseInt(route.buses_needed_next_hour);
  const passengersPerBus = busesNeeded > 0 ? Math.round(ridership / busesNeeded) : 0;

  return (
    <div className="route-info-grid">
      <div className="bento-box metric-box">
        <div className="bento-icon">
          <HiUsers />
        </div>
        <div className="bento-content">
          <h3>Predicted Ridership</h3>
          <p className="metric-value">{ridership}</p>
          <p className="metric-label">Next Hour</p>
        </div>
      </div>

      <div className="bento-box metric-box">
        <div className="bento-icon">
          <MdDirectionsBus />
        </div>
        <div className="bento-content">
          <h3>Buses Needed</h3>
          <p className="metric-value">{busesNeeded}</p>
          <p className="metric-label">Next Hour</p>
        </div>
      </div>

      <div className="bento-box metric-box">
        <div className="bento-icon">
          <TbRulerMeasure />
        </div>
        <div className="bento-content">
          <h3>Route Distance</h3>
          <p className="metric-value">{distance}</p>
          <p className="metric-label">Kilometers</p>
        </div>
      </div>

      <div className="bento-box metric-box">
        <div className="bento-icon">
          <IoStatsChart />
        </div>
        <div className="bento-content">
          <h3>Efficiency</h3>
          <p className="metric-value">{passengersPerBus}</p>
          <p className="metric-label">Passengers per Bus</p>
        </div>
      </div>

      {/* <div className="bento-box status-box">
        <div className="bento-icon" style={{ color: status.color }}>
          <StatusIcon />
        </div>
        <div className="bento-content">
          <h3>Route Status</h3>
          <p className="status-label" style={{ color: status.color }}>{status.label}</p>
          <div className="capacity-bar">
            <div
              className="capacity-fill"
              style={{
                width: `${utilizationPercent}%`,
                background: status.color
              }}
            ></div>
          </div>
          <p className="metric-label">{utilizationPercent}% Capacity</p>
        </div>
      </div> */}

      <div className="bento-box info-box">
        <div className="bento-icon">
          <FaTicketAlt />
        </div>
        <div className="bento-content">
          <h3>Route ID</h3>
          <p className="route-id">{route.route_id}</p>
        </div>
      </div>
    </div>
  );
}

export default RouteInfo;