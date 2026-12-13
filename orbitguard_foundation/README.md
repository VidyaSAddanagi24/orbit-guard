# ORBITGUARD + ActiveSense

## Project Overview
ORBITGUARD is a software-based prototype designed to monitor satellite movement and support Space Domain Awareness in Low Earth Orbit.

It uses simulated LiDAR, Radar and Optical sensor observations to estimate object positions through sensor fusion and identify unusual deviations using anomaly detection.

ActiveSense focuses on prioritizing objects for observation based on tracking uncertainty and potential risk.

## Key Features
- Satellite orbital movement simulation
- Simulated LiDAR, Radar and Optical sensors
- Multi-sensor data fusion
- Position uncertainty estimation
- Residual-based anomaly detection
- Interactive 3D visualization
- Mission Start, Stop and Reset controls
- Initial ActiveSense priority concept

## Technologies Used
- Python
- Streamlit
- NumPy
- Pandas
- Plotly

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Future Enhancements
- TLE-based orbital data integration
- SGP4 orbit propagation
- Extended Kalman Filter (EKF)
- Adaptive observation scheduling
- Collision-risk assessment

## Team 4Flaps
Developed as part of CODERED'26.
