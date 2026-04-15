import os
import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon, Point, LineString
import matplotlib.pyplot as plt
from libpysal.weights import Queen, DistanceBand, W
from fpdf import FPDF
import scipy.sparse

np.random.seed(42)

def generate_data():
    # Simulate a 4x4 grid of polygons representing districts
    polygons = []
    names = []
    for i in range(4):
        for j in range(4):
            # Scale coordinates by 10 to represent km for instance
            poly = Polygon([(i*10, j*10), ((i+1)*10, j*10), ((i+1)*10, (j+1)*10), (i*10, (j+1)*10)])
            polygons.append(poly)
            names.append(f"D_{i}_{j}")
            
    gdf = gpd.GeoDataFrame({'district': names}, geometry=polygons)
    return gdf

def plot_weights(gdf, w, filename, title, highlight_index=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # Plot base polygons
    if highlight_index is not None:
        gdf.plot(ax=ax, color='lightgrey', edgecolor='white')
        gdf.iloc[[highlight_index]].plot(ax=ax, color='salmon', edgecolor='black')
    else:
        gdf.plot(ax=ax, color='lightblue', edgecolor='white')
        
    centroids = gdf.geometry.centroid
    cents_x = centroids.x
    cents_y = centroids.y
    
    # Plot connections
    for i, neighs in w.neighbors.items():
        if highlight_index is not None and i != highlight_index:
            continue
        for j in neighs:
            if highlight_index is not None:
                color = 'red'
                linestyle = '-'
            else:
                color = 'gray'
                linestyle = '-'
            ax.plot([cents_x[i], cents_x[j]],
                    [cents_y[i], cents_y[j]], color=color, linestyle=linestyle, lw=1.5, alpha=0.7)
            
    # Plot centroids
    ax.scatter(cents_x, cents_y, color='k', s=20)
    
    # Optional 25km buffer visualization for distance plot
    if highlight_index is not None and 'Distance' in title:
        circle = plt.Circle((cents_x[highlight_index], cents_y[highlight_index]), 25, 
                            color='blue', fill=False, linestyle='--', label='25 km Threshold')
        ax.add_patch(circle)
        ax.legend()
        
    ax.set_title(title)
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()

def main():
    gdf = generate_data()
    
    # 1. Adjacency matrix (Queen contiguity)
    w_queen = Queen.from_dataframe(gdf)
    plot_weights(gdf, w_queen, "adj_weights.png", "Adjacency Relationships (Queen Contiguity)")
    
    # Extract adjacency matrix for interpretation demo
    adj_matrix = w_queen.sparse.toarray()
    
    # 2. Distance-based spatial weights matrix (Threshold 25km)
    centroids = np.array(list(zip(gdf.geometry.centroid.x, gdf.geometry.centroid.y)))
    w_dist = DistanceBand.from_dataframe(gdf, threshold=25, binary=False, alpha=-1.0) # alpha=-1 is Inverse Distance
    
    # Normalize weights (Row Standardization)
    w_dist.transform = 'r'
    
    # For visualization, create a binary distance band just to show the links within 25km
    w_dist_bin = DistanceBand.from_dataframe(gdf, threshold=25.01, binary=True)
    # Highlight neighborhood of a specific polygon, e.g., index 5 (which is D_1_1)
    plot_weights(gdf, w_dist_bin, "dist_weights.png", "Distance-based Influence (25km Threshold)\nShowing Neighbors of Central District", highlight_index=5)
    
    # Generate PDF
    pdf = FPDF()
    pdf.add_page()
    
    # Header
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, text="Module 9: Spatial Data Analysis", ln=True, align='C')
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, text="Rewel Mumbo. SST 304", ln=True, align='C')
    pdf.ln(5)
    
    # Section 1
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, text="1. Adjacency Matrix & Contiguity", ln=True)
    pdf.set_font("Arial", '', 11)
    t1 = ("Using a simulated polygon grid representing districts, an adjacency matrix was constructed "
          "using Queen contiguity. Queen contiguity defines neighbors as any polygons sharing either an "
          "edge or a single vertex. This is especially useful for analyzing spatial phenomena that "
          "can cross boundaries diagonally (e.g., disease spread or regional interconnectedness).")
    pdf.multi_cell(0, 6, text=t1)
    
    pdf.image("adj_weights.png", w=100)
    pdf.set_x(10)
    pdf.ln(5)
    
    # Section 2
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, text="2. Distance-based Spatial Weights & Normalization", ln=True)
    pdf.set_font("Arial", '', 11)
    t2 = ("A distance-based spatial weights matrix was calculated using an inverse distance function "
          "with a threshold of 25 km between polygon centroids. Districts beyond 25 km from each "
          "other are assigned a weight of 0.\n\n"
          "The matrix was then row-standardized (w.transform = 'r'). Row standardization divides each "
          "neighbor's weight by the sum of all neighbor weights for a given polygon, ensuring that the "
          "row sums equal 1. The significance of normalization is that it transforms the spatial weights "
          "into fractions of total spatial influence. This allows for the computation of spatially lagged "
          "variables (weighted averages of neighboring values) regardless of how many neighbors a specific "
          "district has.")
    pdf.multi_cell(0, 6, text=t2)
    pdf.ln(5)
    
    # Section 3
    pdf.add_page()
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, text="3. Visualizations of Spatial Influence", ln=True)
    pdf.set_font("Arial", '', 11)
    
    pdf.image("dist_weights.png", w=100)
    pdf.set_x(10)
    pdf.ln(5)
    
    t3 = ("The plot above highlights a specific central district and its distance-based neighborhood "
          "under a 25 km threshold. Polygons whose centroids fall within the dashed blue boundary "
          "are identified as valid distance-based neighbors. By comparing this to the queen "
          "contiguity chart, the distance threshold yields a more uniform, radius-based concept of "
          "neighborhood compared to strictly relying on geometric shape borders.")
    pdf.multi_cell(0, 6, text=t3)
    pdf.ln(5)
    
    # Section 4
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, text="4. Interpretation on Spatial Analysis Results", ln=True)
    pdf.set_font("Arial", '', 11)
    
    t4 = ("The choice of spatial weights profoundly affects the outcomes of spatial analyses "
          "(like Moran's I or Spatial Regression metrics). \n\n"
          "- Contiguity matrices (Queen/Rook) emphasize local, direct interaction caused by "
          "shared borders, making them ideal for modeling trade, taxation effects, or immediate policy "
          "spillovers across jurisdictions.\n"
          "- Distance-based matrices (inverse distance/thresholds) assume that interaction purely "
          "decays with geographical extent, irrespective of border shapes. This is better suited for "
          "modeling atmospheric pollution diffusion, gravity-model based commuting patterns, or access "
          "to public facilities.\n\n"
          "If an adjacency model is used where a distance model is more appropriate, one risks either "
          "overstating the relationship of unusually large neighboring polygons, or understating the "
          "influence of nearby but non-bordering entities.")
    pdf.multi_cell(0, 6, text=t4)
    
    # Section 5: Appendix R Script
    pdf.add_page()
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, text="Appendix: R Script", ln=True)
    pdf.set_font("Courier", '', 10)
    
    r_script = """# Module 9 Assignment: Spatial weights and adjacency
# Name: Rewel Mumbo
# Course: SST 304

library(sf)
library(spdep)

# 1. Simulate Polygon Dataset
districts <- st_make_grid(st_bbox(c(xmin=0, ymin=0, xmax=40, ymax=40)), n=c(4,4))
districts_sf <- st_sf(ID = 1:16, geometry = districts)

# Compute Adjacency Matrix (Queen Contiguity)
neighbors_queen <- poly2nb(districts_sf, queen=TRUE)

# Display Neighbors List
print("Queen Contiguity Adjacency Matrix represented as neighbors list:")
print(neighbors_queen)

# Plot Queen Adjacency
plot(st_geometry(districts_sf), border="blue", main="Queen Contiguity Relationships")
plot(neighbors_queen, coords=st_coordinates(st_centroid(districts_sf)), add=TRUE, col="red")

# 2. Distance-based spatial weights matrix (Threshold 25km)
coords <- st_coordinates(st_centroid(districts_sf))

# Threshold distance of 25 mapping
neighbors_dist <- dnearneigh(coords, d1=0, d2=25)

# Calculate inverse distance weights
dist_matrix <- nbdists(neighbors_dist, coords)
inv_distances <- lapply(dist_matrix, function(x) 1/x)

# Normalize the weights (Row standardization - style 'W')
# This ensures the sum of weights for each row exactly equals 1.
weights_dist <- nb2listw(neighbors_dist, glist=inv_distances, style="W")

print("Row-Standardized Distance-Based Weights matrix:")
print(weights_dist)

# Plot Distance-based spatial influence (Neighbors within 25km)
plot(st_geometry(districts_sf), border="gray", main="Distance-based Spatial Influence (<25km)")
plot(neighbors_dist, coords, add=TRUE, col="darkgreen")
"""
    pdf.multi_cell(0, 5, text=r_script)

    filename = "SST304_Module_9_Rewel_Mumbo.pdf"
    pdf.output(filename)
    print(f"Generated {filename}")

if __name__ == "__main__":
    main()
