import React from 'react';
import './RouteInfo.css';
import { HiUsers } from 'react-icons/hi';
import { MdDirectionsBus, MdTrendingUp, MdTrendingDown } from 'react-icons/md';
import { TbRulerMeasure, TbTarget } from 'react-icons/tb';
import { IoStatsChart } from 'react-icons/io5';
import { FaTicketAlt, FaBus, FaRupeeSign } from 'react-icons/fa';
import { BsClock } from 'react-icons/bs';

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

  const ridership = parseInt(route.predicted_ridership);
  const busesNeeded = parseInt(route.buses_required);
  const passengersPerBus = busesNeeded > 0 ? Math.round(ridership / busesNeeded) : 0;
  const hour = route.hour ? parseFloat(route.hour) : 0;
  const date = route.date || '';

  // Efficiency Score - Passengers per kilometer
  const passengersPerKm = distance > 0 ? Math.round(ridership / parseFloat(distance)) : 0;
  const efficiencyScore = passengersPerKm > 500 ? 'Excellent' :
                          passengersPerKm > 300 ? 'Good' :
                          passengersPerKm > 150 ? 'Average' : 'Low';
  const efficiencyColor = passengersPerKm > 500 ? '#10b981' :
                          passengersPerKm > 300 ? '#3b82f6' :
                          passengersPerKm > 150 ? '#f59e0b' : '#ef4444';

  // Operational Cost Estimation (assuming ₹800 per bus per hour)
  const costPerBusPerHour = 800;
  const hourlyCost = busesNeeded * costPerBusPerHour;

  // Time-based Trends
  const getPeriodInfo = (hour) => {
    if (hour >= 7 && hour <= 10) {
      return { period: 'Morning Rush', color: '#f59e0b', icon: MdTrendingUp };
    } else if (hour >= 17 && hour <= 20) {
      return { period: 'Evening Rush', color: '#ef4444', icon: MdTrendingUp };
    } else if (hour >= 11 && hour <= 16) {
      return { period: 'Afternoon', color: '#3b82f6', icon: MdTrendingDown };
    } else if (hour >= 21 || hour <= 6) {
      return { period: 'Off-Peak', color: '#10b981', icon: MdTrendingDown };
    }
    return { period: 'Regular', color: '#6b7280', icon: BsClock };
  };

  const periodInfo = getPeriodInfo(hour);
  const PeriodIcon = periodInfo.icon;

  return (
    <div className="route-info-grid">
      <div className="bento-box metric-box">
        <div className="bento-icon">
          <HiUsers />
        </div>
        <div className="bento-content">
          <h3>Predicted Ridership</h3>
          <p className="metric-value">{ridership.toLocaleString()}</p>
          <p className="metric-label">At {hour}:00</p>
        </div>
      </div>

      <div className="bento-box metric-box">
        <div className="bento-icon">
          <MdDirectionsBus />
        </div>
        <div className="bento-content">
          <h3>Buses Needed</h3>
          <p className="metric-value">{busesNeeded}</p>
          <p className="metric-label">At {hour}:00</p>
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

      <div className="bento-box metric-box">
        <div className="bento-icon">
          <TbTarget />
        </div>
        <div className="bento-content">
          <h3>Efficiency Score</h3>
          <p className="metric-value" style={{ color: efficiencyColor }}>{efficiencyScore}</p>
          <p className="metric-label">{passengersPerKm} passengers/km</p>
        </div>
      </div>

      <div className="bento-box metric-box">
        <div className="bento-icon">
          <FaRupeeSign />
        </div>
        <div className="bento-content">
          <h3>Operational Cost</h3>
          <p className="metric-value">₹{hourlyCost.toLocaleString()}</p>
          <p className="metric-label">Per hour</p>
        </div>
      </div>

      <div className="bento-box metric-box period-box">
        <div className="bento-icon" style={{ color: periodInfo.color }}>
          <PeriodIcon />
        </div>
        <div className="bento-content">
          <h3>Time Period</h3>
          <p className="metric-value" style={{ color: periodInfo.color }}>{periodInfo.period}</p>
          <p className="metric-label">{hour}:00 - {hour + 1}:00</p>
        </div>
      </div>
    </div>
  );
}

export default RouteInfo;