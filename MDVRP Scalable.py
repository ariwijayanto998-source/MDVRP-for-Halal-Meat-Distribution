import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, simpledialog, filedialog
from pulp import LpProblem, LpMinimize, LpVariable, LpBinary, lpSum, LpStatus, LpInteger
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd
import csv
import time
import pulp

class EnhancedMDVRPApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Enhanced MDVRP Solver (Scalable)")
        self.root.geometry("1400x900")
        
        # Data storage
        self.depots = []  # Format: (name, capacity)
        self.customers = []  # Format: (name, demand)
        self.distance_matrix = None
        self.vehicles_per_depot = 2
        self.vehicle_capacity = 10
        self.cost_per_km = 5000
        self.oversupply_cost = 5000
        self.max_vehicles = 10  # Maximum vehicles per depot for large datasets
        
        # Create GUI
        self.create_widgets()
        
    def create_widgets(self):
        # Notebook (Tabbed interface)
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        # Input Tab
        input_frame = ttk.Frame(notebook)
        notebook.add(input_frame, text="Input Data")
        
        # Location Frame
        loc_frame = ttk.LabelFrame(input_frame, text="Location Data", padding=10)
        loc_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        
        # Depot Section
        ttk.Label(loc_frame, text="Depot Name:").grid(row=0, column=0)
        self.depot_name = ttk.Entry(loc_frame)
        self.depot_name.grid(row=0, column=1)
        
        ttk.Label(loc_frame, text="Capacity:").grid(row=0, column=2)
        self.depot_capacity = ttk.Entry(loc_frame, width=8)
        self.depot_capacity.grid(row=0, column=3)
        
        ttk.Button(loc_frame, text="Add Depot", command=self.add_depot).grid(row=0, column=4, padx=5)
        ttk.Button(loc_frame, text="Edit Depot", command=self.edit_depot).grid(row=0, column=5, padx=5)
        ttk.Button(loc_frame, text="Import Depots", command=self.import_depots).grid(row=0, column=6, padx=5)

        # Customer Section
        ttk.Label(loc_frame, text="Customer Name:").grid(row=1, column=0)
        self.customer_name = ttk.Entry(loc_frame)
        self.customer_name.grid(row=1, column=1)
        
        ttk.Label(loc_frame, text="Demand:").grid(row=1, column=2)
        self.customer_demand = ttk.Entry(loc_frame, width=8)
        self.customer_demand.grid(row=1, column=3)
        
        ttk.Button(loc_frame, text="Add Customer", command=self.add_customer).grid(row=1, column=4, padx=5)
        ttk.Button(loc_frame, text="Edit Customer", command=self.edit_customer).grid(row=1, column=5, padx=5)
        ttk.Button(loc_frame, text="Import Customers", command=self.import_customers).grid(row=1, column=6, padx=5)
        
        # Listboxes with scrollbars
        list_frame = ttk.Frame(loc_frame)
        list_frame.grid(row=2, column=0, columnspan=7, pady=10, sticky="nsew")
        
        # Depots listbox
        depots_frame = ttk.Frame(list_frame)
        depots_frame.grid(row=0, column=0, padx=5, sticky="nsew")
        
        ttk.Label(depots_frame, text="Depots").grid(row=0, column=0)
        self.depot_listbox = tk.Listbox(depots_frame, height=12, width=35)
        self.depot_listbox.grid(row=1, column=0, sticky="nsew")
        
        scrollbar_d = ttk.Scrollbar(depots_frame, orient="vertical", command=self.depot_listbox.yview)
        scrollbar_d.grid(row=1, column=1, sticky="ns")
        self.depot_listbox.config(yscrollcommand=scrollbar_d.set)
        
        # Customers listbox
        customers_frame = ttk.Frame(list_frame)
        customers_frame.grid(row=0, column=1, padx=5, sticky="nsew")
        
        ttk.Label(customers_frame, text="Customers").grid(row=0, column=0)
        self.customer_listbox = tk.Listbox(customers_frame, height=12, width=35)
        self.customer_listbox.grid(row=1, column=0, sticky="nsew")
        
        scrollbar_c = ttk.Scrollbar(customers_frame, orient="vertical", command=self.customer_listbox.yview)
        scrollbar_c.grid(row=1, column=1, sticky="ns")
        self.customer_listbox.config(yscrollcommand=scrollbar_c.set)
        
        # Button Frame
        btn_frame = ttk.Frame(loc_frame)
        btn_frame.grid(row=3, column=0, columnspan=7)
        
        ttk.Button(btn_frame, text="Remove Depot", command=self.remove_depot).grid(row=0, column=0, padx=5)
        ttk.Button(btn_frame, text="Remove Customer", command=self.remove_customer).grid(row=0, column=1, padx=5)
        ttk.Button(btn_frame, text="Clear All", command=self.clear_all_data).grid(row=0, column=2, padx=5)
        
        # Distance Matrix Frame
        dist_frame = ttk.LabelFrame(input_frame, text="Distance Matriks", padding=10)
        dist_frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        
        ttk.Button(dist_frame, text="Matriks Inalization", command=self.init_distance_matrix).grid(row=0, column=0, pady=5)
        ttk.Button(dist_frame, text="Edit Matriks", command=self.edit_distance_matrix).grid(row=1, column=0, pady=5)
        ttk.Button(dist_frame, text="Import from CSV", command=self.import_distance_matrix).grid(row=2, column=0, pady=5)
        ttk.Button(dist_frame, text="Export to CSV", command=self.export_distance_matrix).grid(row=3, column=0, pady=5)
        
        self.dist_matrix_label = ttk.Label(dist_frame, text="Matriks jarak belum diinisialisasi")
        self.dist_matrix_label.grid(row=4, column=0)
        
        # Parameters Frame
        param_frame = ttk.LabelFrame(input_frame, text="Parameters", padding=10)
        param_frame.grid(row=1, column=0, columnspan=2, padx=10, pady=10, sticky="ew")
        
        ttk.Label(param_frame, text="Vehicle per Depot:").grid(row=0, column=0)
        self.vehicles_entry = ttk.Entry(param_frame, width=8)
        self.vehicles_entry.insert(0, "1")
        self.vehicles_entry.grid(row=0, column=1)
        
        ttk.Label(param_frame, text="Vehicle Capacity:").grid(row=0, column=2)
        self.capacity_entry = ttk.Entry(param_frame, width=8)
        self.capacity_entry.insert(0, "30")
        self.capacity_entry.grid(row=0, column=3)
        
        ttk.Label(param_frame, text="Cost per km (Rp):").grid(row=0, column=4)
        self.cost_entry = ttk.Entry(param_frame, width=8)
        self.cost_entry.insert(0, "5000")
        self.cost_entry.grid(row=0, column=5)
        
        ttk.Label(param_frame, text="Oversupply Cost (Rp):").grid(row=1, column=0)
        self.oversupply_cost_entry = ttk.Entry(param_frame, width=8)
        self.oversupply_cost_entry.insert(0, "5000")
        self.oversupply_cost_entry.grid(row=1, column=1)
        
        # Solve Button
        ttk.Button(input_frame, text="Solve VRP", command=self.solve_vrp).grid(row=2, column=0, columnspan=2, pady=10)
        
        # Export Button
        self.export_button = ttk.Button(input_frame, text="Export Result", command=self.export_results)
        self.export_button.grid(row=3, column=0, columnspan=2, pady=5)
        self.solution_cache = None

        # Results Tab
        self.results_frame = ttk.Frame(notebook)
        notebook.add(self.results_frame, text="Result")
        
        # Configure grid weights
        input_frame.columnconfigure(0, weight=1)
        input_frame.columnconfigure(1, weight=1)
        loc_frame.columnconfigure(0, weight=1)
        loc_frame.columnconfigure(1, weight=1)
        list_frame.columnconfigure(0, weight=1)
        list_frame.columnconfigure(1, weight=1)
        depots_frame.columnconfigure(0, weight=1)
        customers_frame.columnconfigure(0, weight=1)
        
    def import_depots(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
            
        try:
            df = pd.read_csv(file_path)
            if len(df.columns) < 2:
                messagebox.showerror("Error", "CSV harus memiliki minimal 2 kolom: Nama dan Kapasitas")
                return
                
            new_depots = [(str(row[0]), float(row[1])) for row in df.itertuples(index=False)]
            self.depots.extend(new_depots)
            self.update_depot_listbox()
            messagebox.showinfo("Sukses", f"Berhasil import {len(new_depots)} depots")
        except Exception as e:
            messagebox.showerror("Error", f"Gagal import depots: {str(e)}")
            
    def import_customers(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
            
        try:
            df = pd.read_csv(file_path)
            if len(df.columns) < 2:
                messagebox.showerror("Error", "CSV harus memiliki minimal 2 kolom: Nama dan Permintaan")
                return
                
            new_customers = [(str(row[0]), float(row[1])) for row in df.itertuples(index=False)]
            self.customers.extend(new_customers)
            self.update_customer_listbox()
            messagebox.showinfo("Sukses", f"Berhasil import {len(new_customers)} customers")
        except Exception as e:
            messagebox.showerror("Error", f"Gagal import customers: {str(e)}")
            
    def import_distance_matrix(self):
        if not self.depots or not self.customers:
            messagebox.showerror("Error", "Harap tambahkan minimal 1 depot dan 1 customer terlebih dahulu")
            return
            
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
            
        try:
            # Read CSV without header
            df = pd.read_csv(file_path, header=None)
            expected_size = len(self.depots) + len(self.customers)
            
            if df.shape[0] != expected_size or df.shape[1] != expected_size:
                messagebox.showerror("Error", 
                    f"Matriks jarak harus berukuran {expected_size}x{expected_size} (saat ini: {df.shape[0]}x{df.shape[1]})")
                return
                
            self.distance_matrix = df.values.astype(float)
            self.dist_matrix_label.config(text=f"Matriks jarak terload ({expected_size}x{expected_size})")
            messagebox.showinfo("Sukses", "Matriks jarak berhasil diimport")
        except Exception as e:
            messagebox.showerror("Error", f"Gagal import matriks jarak: {str(e)}")
            
    def export_distance_matrix(self):
        if self.distance_matrix is None:
            messagebox.showerror("Error", "Tidak ada matriks jarak untuk diexport")
            return
            
        file_path = filedialog.asksaveasfilename(defaultextension=".csv", 
                                               filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
            
        try:
            # Get location names for header
            location_names = [d[0] for d in self.depots] + [c[0] for c in self.customers]
            
            with open(file_path, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                
                # Write header row
                writer.writerow([''] + location_names)
                
                # Write data rows
                for i, row in enumerate(self.distance_matrix):
                    writer.writerow([location_names[i]] + list(row))
                    
            messagebox.showinfo("Sukses", f"Matriks jarak berhasil diexport ke:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Gagal export matriks jarak: {str(e)}")
            
    def clear_all_data(self):
        if messagebox.askyesno("Konfirmasi", "Apakah Anda yakin ingin menghapus semua data?"):
            self.depots = []
            self.customers = []
            self.distance_matrix = None
            self.update_depot_listbox()
            self.update_customer_listbox()
            self.dist_matrix_label.config(text="Matriks jarak belum diinisialisasi")
    
    def add_depot(self):
        name = self.depot_name.get()
        if not name:
            messagebox.showerror("Error", "Harap masukkan nama depot")
            return
        
        try:
            capacity = float(self.depot_capacity.get())
            if capacity <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Harap masukkan kapasitas valid (bilangan positif)")
            return
        
        self.depots.append((name, capacity))
        self.update_depot_listbox()
        self.depot_name.delete(0, tk.END)
        self.depot_capacity.delete(0, tk.END)
    
    def edit_depot(self):
        selection = self.depot_listbox.curselection()
        if not selection:
            messagebox.showerror("Error","Pilih depot yang ingin diedit")
            return
        index = selection[0]
        name, old_capacity = self.depots[index]
        new_capacity = simpledialog.askfloat("Edit Kapasitas",f"Masukkan kapasitas baru untuk {name}:", initialvalue=old_capacity)
        if new_capacity is not None and new_capacity > 0:
            self.depots[index] = (name, new_capacity)
            self.update_depot_listbox()
            self.distance_matrix = None
            self.dist_matrix_label.config(text="Matriks jarak belum diinisialisasi")

    def edit_customer(self):
        selection = self.customer_listbox.curselection()
        if not selection:
            messagebox.showerror("Error","Pilih customer yang ingin diedit")
            return
        index = selection[0]
        name, old_demand = self.customers[index]
        new_demand = simpledialog.askfloat("Edit Permintaan",f"Masukkan permintaan baru untuk {name}:", initialvalue=old_demand)
        if new_demand is not None and new_demand > 0:
            self.customers[index] = (name, new_demand)
            self.update_customer_listbox()
            self.distance_matrix = None
            self.dist_matrix_label.config(text="Matriks jarak belum diinisialisasi")
    
    def remove_depot(self):
        selection = self.depot_listbox.curselection()
        if selection:
            index = selection[0]
            del self.depots[index]
            self.update_depot_listbox()
            self.distance_matrix = None
            self.dist_matrix_label.config(text="Matriks jarak belum diinisialisasi")
    
    def update_depot_listbox(self):
        self.depot_listbox.delete(0, tk.END)
        for i, (name, capacity) in enumerate(self.depots):
            self.depot_listbox.insert(tk.END, f"{i+1}. {name} (Kapasitas: {capacity})")
    
    def add_customer(self):
        name = self.customer_name.get()
        if not name:
            messagebox.showerror("Error", "Harap masukkan nama customer")
            return
        
        try:
            demand = float(self.customer_demand.get())
            if demand <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Harap masukkan permintaan valid (bilangan positif)")
            return
        
        self.customers.append((name, demand))
        self.update_customer_listbox()
        self.customer_name.delete(0, tk.END)
        self.customer_demand.delete(0, tk.END)
        self.distance_matrix = None
        self.dist_matrix_label.config(text="Matriks jarak belum diinisialisasi")
    
    def remove_customer(self):
        selection = self.customer_listbox.curselection()
        if selection:
            index = selection[0]
            del self.customers[index]
            self.update_customer_listbox()
            self.distance_matrix = None
            self.dist_matrix_label.config(text="Matriks jarak belum diinisialisasi")
    
    def update_customer_listbox(self):
        self.customer_listbox.delete(0, tk.END)
        for i, (name, demand) in enumerate(self.customers):
            self.customer_listbox.insert(tk.END, f"{i+1}. {name} (Permintaan: {demand})")
    
    def init_distance_matrix(self):
        if not self.depots or not self.customers:
            messagebox.showerror("Error", "Harap tambahkan minimal 1 depot dan 1 customer")
            return
        
        n_locations = len(self.depots) + len(self.customers)
        if n_locations > 50:
            if not messagebox.askyesno("Warning", 
                                     f"Menginisialisasi matriks {n_locations}x{n_locations} mungkin lambat. Lanjutkan?"):
                return
        
        self.distance_matrix = np.zeros((n_locations, n_locations))
        self.dist_matrix_label.config(text=f"Matriks jarak terinisialisasi ({n_locations}x{n_locations})")
    
    def edit_distance_matrix(self):
        if self.distance_matrix is None:
            messagebox.showerror("Error", "Harap inisialisasi matriks jarak terlebih dahulu")
            return
        
        # Create edit window
        edit_win = tk.Toplevel(self.root)
        edit_win.title("Edit Matriks Jarak")
        
        # Create labels for rows and columns
        all_locations = [d[0] for d in self.depots] + [c[0] for c in self.customers]
        
        # Create a canvas with scrollbars
        canvas = tk.Canvas(edit_win)
        scroll_y = ttk.Scrollbar(edit_win, orient="vertical", command=canvas.yview)
        scroll_x = ttk.Scrollbar(edit_win, orient="horizontal", command=canvas.xview)
        
        scroll_y.pack(side="right", fill="y")
        scroll_x.pack(side="bottom", fill="x")
        canvas.pack(side="left", fill="both", expand=True)
        
        canvas.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        
        # Frame inside canvas
        inner_frame = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=inner_frame, anchor="nw")
        
        # Function to update scroll region
        def on_frame_configure(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
        
        inner_frame.bind("<Configure>", on_frame_configure)
        
        # Create header row
        for j, loc in enumerate(all_locations):
            ttk.Label(inner_frame, text=loc).grid(row=0, column=j+1, padx=5, pady=2)
        
        # Create entry widgets for each cell
        self.dist_entries = []
        for i in range(len(all_locations)):
            row_entries = []
            ttk.Label(inner_frame, text=all_locations[i]).grid(row=i+1, column=0, padx=5, pady=2, sticky="e")
            
            for j in range(len(all_locations)):
                if i == j:
                    ttk.Label(inner_frame, text="0").grid(row=i+1, column=j+1, padx=5, pady=2)
                    row_entries.append(None)
                else:
                    entry = ttk.Entry(inner_frame, width=8)
                    entry.insert(0, str(self.distance_matrix[i][j]))
                    entry.grid(row=i+1, column=j+1, padx=5, pady=2)
                    row_entries.append(entry)
            self.dist_entries.append(row_entries)
        
        # Save button
        ttk.Button(edit_win, text="Simpan", command=lambda: self.save_distance_matrix(edit_win)).pack(pady=10)
    
    def save_distance_matrix(self, window):
        try:
            for i in range(len(self.dist_entries)):
                for j in range(len(self.dist_entries[i])):
                    if i != j and self.dist_entries[i][j] is not None:
                        value = float(self.dist_entries[i][j].get())
                        if value < 0:
                            raise ValueError("Jarak tidak boleh negatif")
                        self.distance_matrix[i][j] = value
            
            window.destroy()
            messagebox.showinfo("Sukses", "Matriks jarak berhasil diperbarui")
        except ValueError as e:
            messagebox.showerror("Error", f"Input tidak valid: {str(e)}")
    
    def solve_vrp(self):
        if not self.depots:
            messagebox.showerror("Error", "Harap tambahkan minimal 1 depot")
            return
        if not self.customers:
            messagebox.showerror("Error", "Harap tambahkan minimal 1 customer")
            return
        if self.distance_matrix is None:
            messagebox.showerror("Error", "Harap inisialisasi dan isi matriks jarak")
            return
        
        try:
            self.vehicles_per_depot = int(self.vehicles_entry.get())
            self.vehicle_capacity = float(self.capacity_entry.get())
            self.cost_per_km = float(self.cost_entry.get())
            self.oversupply_cost = float(self.oversupply_cost_entry.get())
            
            if self.vehicles_per_depot <= 0:
                raise ValueError("Jumlah kendaraan per depot harus positif")
            if self.vehicle_capacity <= 0:
                raise ValueError("Kapasitas kendaraan harus positif")
            if self.cost_per_km <= 0:
                raise ValueError("Biaya per km harus positif")
            if self.oversupply_cost <= 0:
                raise ValueError("Biaya oversupply harus positif")
                
        except ValueError as e:
            messagebox.showerror("Error", f"Parameter tidak valid: {str(e)}")
            return
        
        # Check if problem is too large
        total_locations = len(self.depots) + len(self.customers)
        if total_locations > 30:
            if not messagebox.askyesno("Peringatan", 
                                     f"Memecahkan untuk {total_locations} lokasi mungkin memakan waktu lama. Lanjutkan?"):
                return
        
        # Show progress dialog
        progress = tk.Toplevel(self.root)
        progress.title("Memecahkan VRP")
        progress.geometry("300x100")
        
        tk.Label(progress, text="Sedang memecahkan MDVRP...").pack(pady=10)
        progress_bar = ttk.Progressbar(progress, mode="indeterminate")
        progress_bar.pack(fill=tk.X, padx=20)
        progress_bar.start()
        
        # Force update the GUI
        progress.update()
        
        try:
            start_time = time.time()
            solution = self.mdvrp_solver()
            elapsed_time = time.time() - start_time
            
            # Display results
            self.display_results(solution)
            self.solution_cache = solution
            
            messagebox.showinfo("Success", 
                              f"The solution was found in {elapsed_time:.2f} second\n"
                              f"Status: {solution['status']}\n"
                              f"Total Cost: Rp {solution['total_cost']:,.2f}")
        except Exception as e:
            messagebox.showerror("Error", f"Gagal memecahkan VRP: {str(e)}")
        finally:
            progress.destroy()

    def mdvrp_solver(self):
        n_depots = len(self.depots)
        n_customers = len(self.customers)
        n_vehicles = self.vehicles_per_depot
        
        depot_indices = range(n_depots)
        customer_indices = range(n_customers)
        vehicle_indices = range(n_vehicles)
        n_locations = n_depots + n_customers
        location_indices = range(n_locations)
       
        # Create model
        model = LpProblem("Enhanced_MDVRP_Return_To_Depot", LpMinimize)
        
        # Decision variables
        x = LpVariable.dicts("x", 
                           ((i, j, k, d) for i in location_indices
                                         for j in location_indices
                                         for k in vehicle_indices
                                         for d in depot_indices),
                           cat=LpBinary)
        
        # Shortage variables
        shortage = LpVariable.dicts("shortage",
                                  ((k, d) for k in vehicle_indices
                                           for d in depot_indices),
                                  lowBound=0, cat=LpInteger)
        
        # Depot usage variables
        depot_usage = LpVariable.dicts("depot_usage",
                                     depot_indices,
                                     lowBound=0, cat=LpInteger)
        
        # Oversupply variables
        oversupply = LpVariable.dicts("oversupply",
                                    depot_indices,
                                    lowBound=0, cat=LpInteger)
        
        # Real demand served variables
        real_demand_served = LpVariable.dicts("real_demand",
                                            customer_indices,
                                            lowBound=0, cat=LpInteger)
        
    
        # Objective function
        model += lpSum(self.distance_matrix[i][j] * x[i,j,k,d] * self.cost_per_km
                      for i in location_indices
                      for j in location_indices
                      for k in vehicle_indices
                      for d in depot_indices if i != j) + \
                lpSum(shortage[k,d] * self.cost_per_km * 10  # Penalty for shortage
                     for k in vehicle_indices
                     for d in depot_indices) + \
                lpSum(oversupply[d] * self.oversupply_cost  # Cost for unused capacity
                     for d in depot_indices)
        
        # Constraints
        
        # 1. Each customer visited exactly once
        for j in customer_indices:
            model += lpSum(x[i,j+n_depots,k,d]
                         for i in location_indices
                         for k in vehicle_indices
                         for d in depot_indices if i != j+n_depots) == 1
        
        # 2. Vehicle flow constraints
        for k in vehicle_indices:
            for d in depot_indices:
                # Vehicle leaves depot at most once
                model += lpSum(x[d,j,k,d] for j in range(n_depots, n_locations)) <= 1
                
                # Vehicle returns to depot at most once
                model += lpSum(x[i,d,k,d] for i in range(n_depots, n_locations)) <= 1
                
                # If vehicle leaves depot, it must return to same depot
                model += lpSum(x[d,j,k,d] for j in range(n_depots, n_locations)) == \
                         lpSum(x[i,d,k,d] for i in range(n_depots, n_locations))
        
        # 3. Flow conservation for customers
        for h in customer_indices:
            h_idx = h + n_depots
            for k in vehicle_indices:
                for d in depot_indices:
                    model += lpSum(x[i,h_idx,k,d] for i in location_indices if i != h_idx) == \
                             lpSum(x[h_idx,j,k,d] for j in location_indices if j != h_idx)
        
        # 4. Vehicle capacity with shortage
        for k in vehicle_indices:
            for d in depot_indices:
                model += lpSum(self.customers[j-n_depots][1] * x[i,j,k,d]
                              for i in location_indices
                              for j in range(n_depots, n_locations) if i != j) - shortage[k,d] <= self.vehicle_capacity
        
        # 5. Depot capacity constraints
        for d in depot_indices:
            # Depot usage = total vehicle capacity departing
            model += depot_usage[d] == lpSum(
                self.vehicle_capacity * x[d,j,k,d]
                for j in range(n_depots, n_locations)
                for k in vehicle_indices
            )
            
            # Oversupply = depot capacity - depot usage
            model += oversupply[d] == self.depots[d][1] - depot_usage[d]
            model += oversupply[d] >= 0
        
        # 6. Real demand served constraints
        for j in customer_indices:
            model += real_demand_served[j] == lpSum(
                min(self.customers[j][1], self.vehicle_capacity) * x[i,j+n_depots,k,d]
                for i in location_indices
                for k in vehicle_indices
                for d in depot_indices
                if i != j+n_depots
            )
        
        # Solve model with a time limit for large problems
        if n_locations > 20:
            model.solve(pulp.PULP_CBC_CMD(timeLimit=300))  # 5 minute time limit
        else:
            model.solve()
        
        # Extract solution
        solution = {
            "status": LpStatus[model.status],
            "total_distance": sum(self.distance_matrix[i][j] * x[i,j,k,d].value()
                                for i in location_indices
                                for j in location_indices
                                for k in vehicle_indices
                                for d in depot_indices if i != j and x[i,j,k,d].value() == 1),
            "total_cost": model.objective.value(),
            "routes": {},
            "shortage": sum(shortage[k,d].value() for k in vehicle_indices for d in depot_indices),
            "depot_usage": {d: depot_usage[d].value() for d in depot_indices},
            "oversupply": {d: oversupply[d].value() for d in depot_indices},
            "total_oversupply_cost": sum(oversupply[d].value() * self.oversupply_cost for d in depot_indices),
            "real_demand_served": {j: real_demand_served[j].value() for j in customer_indices},
            "total_real_demand": sum(real_demand_served[j].value() for j in customer_indices),
            "locations": [d[0] for d in self.depots] + [c[0] for c in self.customers],
            "demands": [0]*n_depots + [c[1] for c in self.customers],
            "depot_capacities": [d[1] for d in self.depots]
        }
        
        # Extract routes with load information
        for d in depot_indices:
            for k in vehicle_indices:
                route_info = self.extract_route_with_load(n_depots, x, d, k)
                if route_info:
                    route, load_at_nodes = route_info
                    if route[-1] != d:  # Ensure route ends at depot
                        route.append(d)
                        load_at_nodes.append(0)  # Load is 0 when returning to depot
                    
                    route_distance = sum(self.distance_matrix[route[i]][route[i+1]] for i in range(len(route)-1))
                    
                    # Calculate real demand served in this route
                    real_demand = 0
                    demand_breakdown = []
                    for i, node in enumerate(route):
                        if node >= n_depots:  # If customer
                            customer_idx = node - n_depots
                            demand = self.customers[customer_idx][1]
                            served = min(demand, load_at_nodes[i])
                            real_demand += served
                            demand_breakdown.append({
                                "customer": self.customers[customer_idx][0],
                                "demand": demand,
                                "served": served
                            })

                    for i, node in enumerate(route):
                        if node >= n_depots:
                            customer_idx = node - n_depots
                            demand = self.customers[customer_idx][1]

                            served = load_at_nodes[i] - (load_at_nodes[i+1] if i+1 < len(load_at_nodes) else 0)
                            demand_breakdown.append({
                                "customer": self.customers[customer_idx][0],
                                "demand": demand,
                                "served": served
                            })
                    
                    solution["routes"][(d, k)] = {
                        "nodes": route,
                        "load_at_nodes": load_at_nodes,
                        "distance": route_distance,
                        "real_demand": real_demand,
                        "demand_breakdown": demand_breakdown,
                        "shortage": shortage[k,d].value() if shortage[k,d].value() > 0 else 0
                    }
        
        return solution

    def extract_route_with_load(self, n_depots, x, d, k):
        """Extract route with load information at each node"""
        route = []
        current_load = 0
        load_at_nodes = []
        current = d  # Start from depot
        n_locations = len(self.depots) + len(self.customers)
        
        # First pass to get the route order
        temp_route = []
        while True:
            temp_route.append(current)
            next_node = None
            for j in range(n_locations):
                if j != current and x[current,j,k,d].value() == 1:
                    next_node = j
                    break
            
            if next_node is None or next_node == d:
                break
            
            current = next_node
        
        if len(temp_route) <= 1:
            return None
        
        # Second pass to calculate load at each node
        current_load = 0
        for i, node in enumerate(temp_route):
            if node >= n_depots:  # If customer, add demand
                current_load += self.customers[node-n_depots][1]
            load_at_nodes.append(current_load)
        
        return temp_route, load_at_nodes

    def export_results(self):
        if not self.solution_cache:
            messagebox.showerror("Error","Belum ada hasil yang bisa diekspor. Jalankan dulu 'Solve VRP'.")
            return
        
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text files","*.txt")])
        if not path:
            return
        
        with open(path, "w", encoding="utf-8") as f:
            sol = self.solution_cache
            f.write(f"Status: {sol['status']}\n")
            f.write(f"Total Distance: {sol['total_distance']:.2f} km\n")
            f.write(f"Total Cost: Rp {sol['total_cost']:,.2f}\n")
            f.write(f"Total Shortage: {sol['shortage']} units\n")
            f.write(f"Total Real Demand Served: {sol['total_real_demand']}\n")
            f.write(f"Total Oversupply Cost: Rp {sol['total_oversupply_cost']:,.2f}\n\n")
            
            f.write("=== Depot Usage ===\n")
            for d in range(len(self.depots)):
                depot_name = self.depots[d][0]
                capacity = self.depots[d][1]
                usage = sol['depot_usage'][d]
                oversupply = sol['oversupply'][d]
                f.write(f"{depot_name}: Used {usage}/{capacity} (Oversupply: {oversupply})\n")
            
            f.write("\n=== Rute ===\n")
            for (d, k), route_info in sol['routes'].items():
                depot_name = self.depots[d][0]
                f.write(f"\nVehicle {k+1} from Depot {depot_name}:\n")
                f.write(f"Total Jarak: {route_info['distance']:.2f} km\n")
                f.write(f"Real Demand Served: {route_info['real_demand']}\n")
                if route_info['shortage'] > 0:
                    f.write(f"Shortage: {route_info['shortage']}\n")
                
                f.write("Rute:\n")
                for i, node in enumerate(route_info['nodes']):
                    if node < len(self.depots):
                        loc_name = self.depots[node][0]
                        loc_type = "Depot"
                    else:
                        customer_idx = node - len(self.depots)
                        loc_name = self.customers[customer_idx][0]
                        loc_type = "Customer"
                    
                    load = route_info['load_at_nodes'][i] if i < len(route_info['load_at_nodes']) else 0
                    f.write(f"- {loc_name} ({loc_type})")
                    if loc_type == "Customer":
                        demand = self.customers[customer_idx][1]
                        served = min(demand, load)
                        f.write(f" | Demand: {demand} | Served: {served}")
                    f.write(f" | Load: {load}\n")
            
        messagebox.showinfo("Sukses", f"Hasil berhasil diekspor ke:\n{path}")

    def create_visualization(self, solution):
        fig, ax = plt.subplots(figsize=(7, 5))
        
        # Create positions for visualization (circular layout)
        n_locations = len(solution["locations"])
        theta = np.linspace(0, 2*np.pi, n_locations, endpoint=False)
        radius = 10
        pos = {i: (radius * np.cos(theta[i]), radius * np.sin(theta[i])) for i in range(n_locations)}
        
        # Plot depots and customers
        for i, loc in enumerate(solution["locations"]):
            if i < len(self.depots):
                ax.plot(pos[i][0], pos[i][1], 'ks', markersize=12, markeredgewidth=2)
                ax.text(pos[i][0], pos[i][1], f'D{i+1}\n{loc}\n({solution["depot_usage"][i]:.1f}/{self.depots[i][1]}', 
                        ha='center', va='center', fontsize=8)
            else:
                ax.plot(pos[i][0], pos[i][1], 'bo', markersize=10)
                ax.text(pos[i][0], pos[i][1], f'C{i+1-len(self.depots)}\n{loc}\n({solution["demands"][i]})', 
                        ha='center', va='center', fontsize=8)
        
        # Plot routes with load information
        colors = plt.cm.tab20.colors
        for route_key in solution["routes"]:
            d, k = route_key
            route = solution["routes"][route_key]
            color = colors[(d * self.vehicles_per_depot + k) % len(colors)]
            
            x_vals = [pos[node][0] for node in route["nodes"]]
            y_vals = [pos[node][1] for node in route["nodes"]]
            
            # Draw the route path
            line, = ax.plot(x_vals, y_vals, '-', color=color, linewidth=2, 
                           label=f'V{k+1} (D{d+1})')
            
            # Add load information along the route
            for i, node in enumerate(route["nodes"]):
                load = route["load_at_nodes"][i]
                if i > 0:  # Don't show load at starting depot
                    ax.text(pos[node][0]*1.1, pos[node][1]*1.1, f'{load:.1f}', 
                            color=color, fontsize=8)
        
        ax.set_title('Vehicle Routes Visualization', pad=20)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.axis('equal')
        ax.grid(True)
        plt.tight_layout()
        
        return fig    

    def display_results(self, solution):

        # Clear previous results
        for widget in self.results_frame.winfo_children():
            widget.destroy()

        # Create main container with two frames (left for results, right for visualization)
        main_container = ttk.Frame(self.results_frame)
        main_container.pack(fill=tk.BOTH, expand=True)

        # Left frame for scrollable results
        left_frame = ttk.Frame(main_container)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Right frame for visualization
        right_frame = ttk.Frame(main_container, width=500)  # Fixed width for visualization
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)

        # Create scrollable canvas for left frame
        canvas = tk.Canvas(left_frame)
        scrollbar = ttk.Scrollbar(left_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Summary section
        summary_frame = ttk.LabelFrame(scrollable_frame, text="Solution Summary", padding=10)
        summary_frame.pack(fill="x", padx=10, pady=5)
        
        ttk.Label(summary_frame, text=f"Status: {solution['status']}").pack(anchor="w")
        ttk.Label(summary_frame, text=f"Total Distance: {solution['total_distance']:.2f} km").pack(anchor="w")
        ttk.Label(summary_frame, text=f"Total Cost: Rp {solution['total_cost']:,.2f}").pack(anchor="w")
        ttk.Label(summary_frame, text=f"Total Real Demand Served: {solution['total_real_demand']}").pack(anchor="w")
        ttk.Label(summary_frame, text=f"Total Shortage: {solution['shortage']} units").pack(anchor="w")
        ttk.Label(summary_frame, text=f"Total Oversupply Cost: Rp {solution['total_oversupply_cost']:,.2f}").pack(anchor="w")
        
        # Depot usage section
        depot_frame = ttk.LabelFrame(scrollable_frame, text="Depot Usage", padding=10)
        depot_frame.pack(fill="x", padx=10, pady=5)
        
        for d in range(len(self.depots)):
            depot_name = self.depots[d][0]
            capacity = self.depots[d][1]
            usage = solution['depot_usage'][d]
            oversupply = solution['oversupply'][d]
            
            frame = ttk.Frame(depot_frame)
            frame.pack(fill="x", pady=2)
            
            ttk.Label(frame, text=f"{depot_name}:", width=20).pack(side="left")
            ttk.Label(frame, text=f"Used {usage}/{capacity}").pack(side="left")
            ttk.Label(frame, text=f"(Oversupply: {oversupply})").pack(side="left")
        
        # Routes section
        routes_frame = ttk.LabelFrame(scrollable_frame, text="Vehicle Routes", padding=10)
        routes_frame.pack(fill="x", padx=10, pady=5)

        for (d, k), route_info in solution['routes'].items():
            depot_name = self.depots[d][0]
            
            route_group = ttk.LabelFrame(routes_frame, text=f"Vehicle {k+1} from Depot {depot_name}", padding=5)
            route_group.pack(fill="x", padx=5, pady=5)
            
            # Route info
            info_frame = ttk.Frame(route_group)
            info_frame.pack(fill="x")
            
            ttk.Label(info_frame, text=f"Total Distance: {route_info['distance']:.2f} km").pack(side="left", padx=5)
            ttk.Label(info_frame, text=f"Real Demand Served: {route_info['real_demand']}").pack(side="left", padx=5)
            if route_info['shortage'] > 0:
                ttk.Label(info_frame, text=f"Shortage: {route_info['shortage']}", foreground="red").pack(side="left", padx=5)
            
            # Route details in a treeview
            columns = ("No", "Location", "Type", "Demand", "Served", "Load", "Action")
            tree = ttk.Treeview(route_group, columns=columns, show="headings", height=min(10, len(route_info['nodes'])))
            
            for col in columns:
                tree.heading(col, text=col)
                tree.column(col, width=80, anchor="center")
            
            tree.column("No", width=40)
            tree.column("Location", width=120)
            tree.column("Action", width=80)
            
            # Ensure route starts and ends at depot
            if route_info['nodes'][0] != d:
                route_info['nodes'].insert(0, d)
                route_info['load_at_nodes'].insert(0, self.vehicle_capacity)
            
            if route_info['nodes'][-1] != d:
                route_info['nodes'].append(d)
                route_info['load_at_nodes'].append(0)
            
            # Calculate initial load (vehicle capacity when leaving depot)
            current_load = self.vehicle_capacity
            
            for i, node in enumerate(route_info['nodes']):
                if node < len(self.depots):
                    loc_name = self.depots[node][0]
                    loc_type = "Depot"
                    demand = ""
                    served = ""
                    load = current_load
                    action = "Start" if i == 0 else "Return"
                    
                    # Reset load when returning to depot
                    if action == "Return":
                        current_load = 0
                else:
                    customer_idx = node - len(self.depots)
                    loc_name = self.customers[customer_idx][0]
                    loc_type = "Customer"
                    demand = self.customers[customer_idx][1]
                    
                    # Calculate how much we can serve (minimum of remaining load and demand)
                    served = min(current_load, demand)
                    current_load -= served
                    load = current_load
                    action = "Deliver"
                
                tree.insert("", "end", values=(
                    i+1,
                    loc_name,
                    loc_type,
                    demand if loc_type == "Customer" else "",
                    served if loc_type == "Customer" else "",
                    load,
                    action
                ))
            
            tree.pack(fill="x", padx=5, pady=5)

        # Visualization in the right frame
        fig = self.create_visualization(solution)
        canvas_viz = FigureCanvasTkAgg(fig, master=right_frame)
        canvas_viz.draw()
        canvas_viz.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

if __name__ == "__main__":
    root = tk.Tk()
    app = EnhancedMDVRPApp(root)
    root.mainloop()







