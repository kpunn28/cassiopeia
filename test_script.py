from poliastro.examples import molniya
from poliastro.plotting import OrbitPlotter

# Create plotter and plot the Molniya orbit
op = OrbitPlotter()
op.plot(molniya)
print("Molniya orbit plotted successfully")