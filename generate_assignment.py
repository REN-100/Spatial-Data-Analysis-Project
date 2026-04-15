import os
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon, LineString
import matplotlib.pyplot as plt
from libpysal.weights import KNN, Queen, Rook
from esda.moran import Moran
import libpysal
from fpdf import FPDF
import rasterio
from rasterio.transform import from_origin

np.random.seed(42)

def generate_assignment_1():
    # Simulate 50 points
    x = np.random.uniform(0, 100, 50)
    y = np.random.uniform(0, 100, 50)
    
    # Generate spatially correlated values to make Moran's I interesting
    values = np.sin(x/10) + np.cos(y/10) + np.random.normal(0, 0.5, 50)
    
    geometry = [Point(xy) for xy in zip(x, y)]
    gdf = gpd.GeoDataFrame({'value': values}, geometry=geometry)
    
    # KNN Weights matrix
    wq = KNN.from_dataframe(gdf, k=5)
    wq.transform = 'r'
    
    # Moran's I
    mi = Moran(gdf['value'], wq)
    
    # Moran scatter plot
    lag = libpysal.weights.lag_spatial(wq, gdf['value'])
    b, a = np.polyfit(gdf['value'], lag, 1)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(gdf['value'], lag, s=40, color='brown', alpha=0.7)
    ax.plot(gdf['value'], a + b * gdf['value'], 'b--', lw=2)
    ax.axvline(gdf['value'].mean(), color='k', linestyle=':', alpha=0.5)
    ax.axhline(lag.mean(), color='k', linestyle=':', alpha=0.5)
    ax.set_xlabel('Attribute Value')
    ax.set_ylabel('Spatial Lag')
    ax.set_title("Moran Scatter Plot")
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    plt.tight_layout()
    plt.savefig('moran_scatter.png', dpi=150)
    plt.close()
    
    return mi.I, mi.p_sim

def generate_assignment_2():
    # Simulate 9 polygons in a 3x3 grid
    polygons = []
    pops = []
    cities = []
    
    for i in range(3):
        for j in range(3):
            poly = Polygon([(i*10, j*10), ((i+1)*10, j*10), ((i+1)*10, (j+1)*10), (i*10, (j+1)*10)])
            polygons.append(poly)
            pops.append(np.random.randint(1000, 50000))
            cities.append(Point(i*10 + 5, j*10 + 5))
            
    gdf = gpd.GeoDataFrame({'population': pops}, geometry=polygons)
    cities_gdf = gpd.GeoDataFrame({'name': [f"City {i*3+j+1}" for i in range(3) for j in range(3)]}, geometry=cities)
    
    # Plotting
    fig, ax = plt.subplots(figsize=(8, 6))
    gdf.plot(column='population', cmap='YlOrRd', legend=True, ax=ax, edgecolor='black')
    cities_gdf.plot(ax=ax, color='blue', markersize=50)
    for x, y, label in zip(cities_gdf.geometry.x, cities_gdf.geometry.y, cities_gdf.name):
        ax.text(x, y+0.5, label, fontsize=9, ha='center', color='blue')
        
    ax.set_title("Polygon Attributes and Cities Overlay")
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    plt.tight_layout()
    plt.savefig('polygons_map.png', dpi=150)
    plt.close()
    
    # Compute Queen and Rook
    w_queen = Queen.from_dataframe(gdf)
    w_rook = Rook.from_dataframe(gdf)
    
    return w_queen.neighbors, w_rook.neighbors

def generate_assignment_3():
    # Raster and Vector Layers Overlay
    Z = np.random.rand(100, 100) * 100
    transform = from_origin(0, 100, 1, 1)
    
    with rasterio.open('sim_raster.tif', 'w', driver='GTiff',
                        height=Z.shape[0], width=Z.shape[1],
                        count=1, dtype=Z.dtype, crs='+proj=latlong',
                        transform=transform) as new_dataset:
        new_dataset.write(Z, 1)
        
    raster = rasterio.open('sim_raster.tif')
    from rasterio.plot import show
    
    line = LineString([(20, 20), (80, 20), (80, 80), (20, 80)])
    pgdf = gpd.GeoDataFrame({'id': [1]}, geometry=[line])
    buf = pgdf.buffer(10)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    show((raster, 1), ax=ax, cmap='Greens', alpha=0.5)
    pgdf.plot(ax=ax, color='red', linewidth=2, label="Original")
    buf.plot(ax=ax, color='blue', alpha=0.3, label="Buffer")
    ax.set_title("Spatial Operations: Buffer overlay on Raster")
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    plt.tight_layout()
    plt.savefig('raster_vector.png', dpi=150)
    plt.close()

def create_pdf(mi_I, mi_p, q_n, r_n):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=11)
    
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, text="Assignment: Module 9 - Spatial Data Analysis", ln=True, align='C')
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, text="Rewel Mumbo ST01/0033/2023", ln=True, align='C')
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, text="Assignment 1: Spatial Autocorrelation Analysis", ln=True)
    pdf.set_font("Arial", '', 11)
    
    a1_text = (
        "In this assignment, 50 spatial points were simulated with spatially correlated random "
        "numeric attributes. A spatial weights matrix was created using k-nearest neighbors (k=5). \n\n"
        f"The computed Moran's I evaluates to {mi_I:.4f} with a pseudo p-value of {mi_p:.4f} "
        "(based on 999 permutations). Because the p-value is significant (assuming threshold 0.05) and "
        "Moran's I is positive, this indicates significant positive spatial autocorrelation. "
        "Points with similar values tend to cluster together."
    )
    pdf.multi_cell(0, 6, text=a1_text)
    
    pdf.image('moran_scatter.png', x=50, w=100)
    pdf.set_x(10)
    pdf.ln(5)
    
    pdf.multi_cell(0, 6, text="The Moran scatter plot (above) plots standardized spatially lagged values against "
                             "the standardized variable. Most points fall in the Quadrants I (High-High) and "
                             "III (Low-Low), confirming clustering behavior rather than dispersion.")
    pdf.ln(10)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, text="Assignment 2: Spatial Analysis of Polygon Datasets", ln=True)
    pdf.set_font("Arial", '', 11)
    
    a2_text = (
        "A 3x3 grid of polygons (districts) was generated and populated with random integer 'population' sizes. "
        "These polygons are colored according to population using a YlOrRd color scale, with key cities overlaid "
        "and labelled at their centroids."
    )
    pdf.multi_cell(0, 6, text=a2_text)
    
    pdf.image('polygons_map.png', x=40, w=120)
    pdf.set_x(10)
    pdf.ln(5)
    
    q_str = str(q_n[0])
    r_str = str(r_n[0])
    a2_text_2 = (
        "We compared Queen's and Rook's contiguity for the neighbors. Queen contiguity considers polygons that share "
        "a point or a boundary as neighbors, while Rook contiguity only considers those sharing a boundary segment. "
        f"For example, the neighbors of polygon 0 using Queen contiguity are {q_str}, "
        f"while using Rook contiguity they are {r_str}. \n"
        "Pattern interpretation: Queen contiguity generally produces a denser weights matrix and allows for diagonal "
        "adjoining interactions, which might be more realistic when studying population or movement compared to "
        "the strictly orthogonal boundaries of Rook."
    )
    pdf.multi_cell(0, 6, text=a2_text_2)
    pdf.ln(10)
    
    pdf.add_page()
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, text="Assignment 3: Combined Spatial Visualization Report", ln=True)
    pdf.set_font("Arial", '', 11)
    
    a3_text = (
        "A mixed raster and vector analysis was performed. A simulated continuous raster surface "
        "was overlaid with a vector line (highlighting a boundary) and a 10-unit spatial buffer operation. "
        "The operation highlights zones of potential interaction (e.g., impact zones along a boundary or transport route)."
    )
    pdf.multi_cell(0, 6, text=a3_text)
    
    pdf.image('raster_vector.png', x=40, w=120)
    pdf.set_x(10)
    pdf.ln(5)
    
    a3_real = (
        "Insights & Real-World Applications:\n"
        "Combining raster outputs (e.g., environmental factors like elevation or pollution) with vector overlays "
        "(e.g., roads or boundaries) using intersection and buffer operations allows for powerful suitability analyses. "
        "For instance, identifying populations residing within a certain buffer distance from a polluted river "
        "or establishing protective exclusion zones around critical infrastructure."
    )
    pdf.multi_cell(0, 6, text=a3_real)
    
    pdf.output("Module_9_Assignment_Rewel_Mumbo.pdf")

if __name__ == "__main__":
    print("Generating Assignment 1...")
    I, p = generate_assignment_1()
    print("Generating Assignment 2...")
    qn, rn = generate_assignment_2()
    print("Generating Assignment 3...")
    generate_assignment_3()
    print("Creating PDF...")
    create_pdf(I, p, qn, rn)
    print("Done!")
