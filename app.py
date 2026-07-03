import sys
import io
import pandas as pd
import matplotlib.pyplot as plt
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QFileDialog, QGridLayout, QFrame, QMessageBox, QComboBox, QTextEdit,
    QTableWidget, QTableWidgetItem
)
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from sklearn.linear_model import LinearRegression
import numpy as np


class SalesDashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sales Analyzer Dashboard")
        self.setGeometry(100, 100, 1400, 800)
        self.data = pd.DataFrame()

        # Raw string containing the user's sample CSV data
        self.sample_csv_data = """Date,Order_ID,Customer_ID,Product,Category,Region,Units,Price,Cost,Sales,Stock
2024-01-03,1001,C001,Shirt,Clothing,North,5,25,15,125,40
2024-01-05,1002,C002,Pants,Clothing,East,3,30,18,90,70
2024-01-10,1003,C003,Shoes,Footwear,South,2,50,30,100,25
2024-01-15,1004,C004,Watch,Accessories,West,1,100,60,100,15
2024-02-01,1005,C001,Shirt,Clothing,North,7,25,15,175,40
2024-02-03,1006,C002,Shirt,Clothing,South,6,25,15,150,40
2024-02-05,1007,C005,Pants,Clothing,East,4,30,18,120,70
2024-02-07,1008,C006,Shoes,Footwear,West,3,50,30,150,25
2024-02-15,1009,C007,Watch,Accessories,North,2,100,60,200,15
2024-03-01,1010,C003,Shirt,Clothing,East,8,25,15,200,40
2024-03-04,1011,C004,Pants,Clothing,South,5,30,18,150,70
2024-03-07,1012,C008,Shoes,Footwear,West,3,50,30,150,25
2024-03-10,1013,C009,Watch,Accessories,North,2,100,60,200,15
2024-03-14,1014,C010,Shirt,Clothing,South,9,25,15,225,40
2024-04-01,1015,C001,Pants,Clothing,East,6,30,18,180,70
2024-04-04,1016,C002,Watch,Accessories,West,1,100,60,100,15
2024-04-07,1017,C005,Shirt,Clothing,North,10,25,15,250,40
2024-04-09,1018,C006,Shoes,Footwear,South,4,50,30,200,25
2024-04-12,1019,C011,Watch,Accessories,East,3,100,60,300,15
2024-04-20,1020,C012,Pants,Clothing,West,6,30,18,180,70
2024-05-01,1021,C003,Shirt,Clothing,North,7,25,15,175,40
2024-05-05,1022,C004,Shoes,Footwear,South,3,50,30,150,25
2024-05-10,1023,C005,Watch,Accessories,West,2,100,60,200,15
2024-05-15,1024,C006,Pants,Clothing,East,5,30,18,150,70
2024-05-20,1025,C007,Shirt,Clothing,North,8,25,15,200,40
2024-06-01,1026,C008,Watch,Accessories,South,2,100,60,200,15
2024-06-05,1027,C009,Shoes,Footwear,East,4,50,30,200,25
2024-06-10,1028,C010,Pants,Clothing,West,5,30,18,150,70
2024-06-15,1029,C011,Shirt,Clothing,North,6,25,15,150,40
2024-06-20,1030,C012,Watch,Accessories,South,1,100,60,100,15
2024-06-25,1031,C013,Hoodie,Clothing,East,3,40,25,120,60
2024-07-01,1032,C014,Sneakers,Footwear,North,2,60,35,120,50
2024-07-05,1033,C015,Belt,Accessories,West,4,20,10,80,80
2024-07-10,1034,C016,Shirt,Clothing,South,5,25,15,125,40
2024-07-12,1035,C017,Pants,Clothing,East,6,30,18,180,70
2024-07-15,1036,C018,Shoes,Footwear,North,3,50,30,150,25
2024-07-20,1037,C019,Watch,Accessories,West,2,100,60,200,15
2024-07-25,1038,C020,Hoodie,Clothing,South,4,40,25,160,60
2024-08-01,1039,C021,Shirt,Clothing,East,7,25,15,175,40
2024-08-05,1040,C022,Pants,Clothing,North,5,30,18,150,70"""

        # ---------------- Main layout ----------------
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout()
        main_widget.setLayout(main_layout)

        # ---------------- Sidebar ----------------
        sidebar_layout = QVBoxLayout()
        title_label = QLabel("Sales Data Analyzer")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("color:white; font-weight:bold; font-size:18px; margin-bottom:20px;")
        sidebar_layout.addWidget(title_label)

        self.buttons = {}
        panel_names = ["Load CSV", "Summary Dashboard", "Data Visualization",
                       "Trends Analysis", "Sales Forecasting", "Product Recommendation",
                       "Export Recommendations"]
        for name in panel_names:
            btn = QPushButton(name)
            btn.setFixedHeight(50)
            btn.setStyleSheet("color:white; font-weight:bold; font-size:14px; background-color:black;")
            sidebar_layout.addWidget(btn)
            self.buttons[name] = btn

        sidebar_layout.addStretch()
        sidebar_widget = QWidget()
        sidebar_widget.setLayout(sidebar_layout)
        sidebar_widget.setStyleSheet("background-color:black;")
        main_layout.addWidget(sidebar_widget, 1)

        # ---------------- Main panel ----------------
        self.panel = QVBoxLayout()
        main_panel_widget = QWidget()
        main_panel_widget.setLayout(self.panel)
        main_panel_widget.setStyleSheet("background-color:#F0F0F0;")
        main_layout.addWidget(main_panel_widget, 4)
        self.content_frame = QVBoxLayout()
        self.panel.addLayout(self.content_frame)
        self.panel.setAlignment(Qt.AlignCenter)

        # ---------------- Connect buttons ----------------
        self.buttons["Load CSV"].clicked.connect(self.load_csv)
        self.buttons["Summary Dashboard"].clicked.connect(self.show_summary)
        self.buttons["Data Visualization"].clicked.connect(self.show_data_visualization)
        self.buttons["Trends Analysis"].clicked.connect(self.show_trends_analysis)
        self.buttons["Sales Forecasting"].clicked.connect(self.show_sales_forecast)
        self.buttons["Product Recommendation"].clicked.connect(self.show_product_recommendation)
        self.buttons["Export Recommendations"].clicked.connect(self.export_recommendations)

        # Show initial welcome state with instructions and download button
        self.show_welcome_screen()

    # ---------------- Welcome Screen (Initial Setup) ----------------
    def show_welcome_screen(self):
        self.clear_panel()
        
        welcome_widget = QWidget()
        welcome_layout = QVBoxLayout()
        welcome_layout.setAlignment(Qt.AlignCenter)
        welcome_layout.setSpacing(20)
        
        info_label = QLabel("Please load a CSV dataset to begin analysis.")
        info_label.setStyleSheet("font-size: 18px; font-weight: bold; color: #333333;")
        info_label.setAlignment(Qt.AlignCenter)
        welcome_layout.addWidget(info_label)
        
        btn_layout = QHBoxLayout()
        btn_layout.setAlignment(Qt.AlignCenter)
        btn_layout.setSpacing(15)
        
        upload_btn = QPushButton("Upload CSV")
        upload_btn.setFixedSize(180, 45)
        upload_btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; font-size: 14px; border-radius: 5px;")
        upload_btn.clicked.connect(self.load_csv)
        
        download_btn = QPushButton("Download Sample CSV")
        download_btn.setFixedSize(180, 45)
        download_btn.setStyleSheet("background-color: #008CBA; color: white; font-weight: bold; font-size: 14px; border-radius: 5px;")
        download_btn.clicked.connect(self.download_sample_csv)
        
        btn_layout.addWidget(upload_btn)
        btn_layout.addWidget(download_btn)
        welcome_layout.addLayout(btn_layout)
        
        welcome_widget.setLayout(welcome_layout)
        self.content_frame.addWidget(welcome_widget, alignment=Qt.AlignCenter)

    def download_sample_csv(self):
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Sample CSV", "sample_sales_data.csv", "CSV Files (*.csv)")
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(self.sample_csv_data.strip())
                QMessageBox.information(self, "Success", f"Sample CSV downloaded successfully to:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Could not save file: {str(e)}")

    # ---------------- Load CSV ----------------
    def load_csv(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open CSV", "", "CSV Files (*.csv)")
        if file_path:
            self.data = pd.read_csv(file_path)
            for col in ['Units', 'Price', 'Product', 'Region', 'Category', 'Date', 'Stock']:
                if col not in self.data.columns:
                    self.data[col] = 0 if col in ['Units', 'Price', 'Stock'] else "Unknown"
            self.data['Sales'] = self.data['Units'] * self.data['Price']
            self.data['Date'] = pd.to_datetime(self.data['Date'])
            QMessageBox.information(self, "Success", "CSV Uploaded Successfully!")
            self.show_summary()  # Redirect directly to Summary Dashboard after successful load

    # ---------------- Clear main panel ----------------
    def clear_panel(self):
        for i in reversed(range(self.content_frame.count())):
            widget = self.content_frame.itemAt(i).widget()
            if widget is not None:
                widget.setParent(None)
            else:
                layout = self.content_frame.itemAt(i).layout()
                if layout is not None:
                    self.clear_layout(layout)

    def clear_layout(self, layout):
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
            else:
                self.clear_layout(item.layout())

    # ---------------- Summary Dashboard ----------------
    def show_summary(self):
        if self.data.empty:
            QMessageBox.warning(self, "Warning", "No CSV loaded!")
            self.show_welcome_screen()
            return
        self.clear_panel()

        total_sales = self.data['Sales'].sum()
        total_units = self.data['Units'].sum()
        top_product = self.data.groupby('Product')['Sales'].sum().idxmax()
        least_product = self.data.groupby('Product')['Sales'].sum().idxmin()
        top_region = self.data.groupby('Region')['Sales'].sum().idxmax()
        least_region = self.data.groupby('Region')['Sales'].sum().idxmin()
        total_orders = len(self.data)

        grid = QGridLayout()
        grid.setHorizontalSpacing(60)
        grid.setVerticalSpacing(50)

        metrics = [
            ("Total Sales", f"${total_sales:,.2f}"),
            ("Total Units Sold", f"{total_units}"),
            ("Top Selling Product", top_product),
            ("Top Region", top_region),
            ("Number of Orders", total_orders),
            ("Least & Best Products / Regions",
             f"Best Product: {top_product}\nLeast Product: {least_product}\nTop Region: {top_region}\nLowest Region: {least_region}")
        ]

        for i, (title, value) in enumerate(metrics):
            box = QFrame()
            box.setStyleSheet("background-color:#D8BFD8; color:black; border-radius:10px;")
            box.setFixedSize(450, 220)
            box_layout = QVBoxLayout()
            lbl_title = QLabel(title)
            lbl_title.setAlignment(Qt.AlignCenter)
            lbl_title.setStyleSheet("font-weight:bold; font-size:16px;")
            lbl_value = QLabel(str(value))
            lbl_value.setAlignment(Qt.AlignCenter)
            lbl_value.setStyleSheet("font-size:16px; font-weight:bold;")
            box_layout.addWidget(lbl_title)
            box_layout.addWidget(lbl_value)
            box.setLayout(box_layout)
            grid.addWidget(box, i//2, i%2, alignment=Qt.AlignCenter)

        grid_widget = QWidget()
        grid_widget.setLayout(grid)
        self.content_frame.addWidget(grid_widget, alignment=Qt.AlignCenter)

    # ---------------- Data Visualization ----------------
    def show_data_visualization(self):
        if self.data.empty:
            QMessageBox.warning(self, "Warning", "No CSV loaded!")
            self.show_welcome_screen()
            return
        self.clear_panel()

        grid = QGridLayout()
        grid.setSpacing(0)
        grid.setContentsMargins(0, 0, 0, 0)

        def create_container(fig):
            box = QFrame()
            box.setStyleSheet("background-color:#AFEEEE; border: 3px solid #333333; border-radius: 10px;")
            layout = QVBoxLayout()
            layout.setContentsMargins(5,5,5,5)
            canvas = FigureCanvas(fig)
            layout.addWidget(canvas)
            box.setLayout(layout)
            return box

        # Sales Trends
        fig1, ax1 = plt.subplots()
        sales_trend = self.data.groupby('Date')['Sales'].sum().reset_index()
        ax1.plot(sales_trend['Date'], sales_trend['Sales'], color='blue', marker='o', label='Total Sales')
        ax1.set_title("Sales Trends")
        ax1.set_xlabel("Date")
        ax1.set_ylabel("Total Sales")
        ax1.legend()
        box1 = create_container(fig1)
        grid.addWidget(box1, 0, 0)

        # Top Products
        fig2, ax2 = plt.subplots()
        top_products = self.data.groupby('Product')['Sales'].sum().sort_values(ascending=False).head(5)
        ax2.bar(top_products.index, top_products.values, color='green')
        ax2.set_title("Top Products")
        ax2.set_xlabel("Product")
        ax2.set_ylabel("Total Sales")
        ax2.legend(["Sales"])
        box2 = create_container(fig2)
        grid.addWidget(box2, 0, 1)

        # Sales by Region
        fig3, ax3 = plt.subplots()
        region_sales = self.data.groupby('Region')['Sales'].sum()
        ax3.pie(region_sales.values, labels=region_sales.index, autopct='%1.1f%%')
        ax3.set_title("Sales by Region")
        box3 = create_container(fig3)
        grid.addWidget(box3, 1, 0)

        # Category-wise Sales
        fig4, ax4 = plt.subplots()
        category_sales = self.data.groupby('Category')['Sales'].sum()
        ax4.pie(category_sales.values, labels=category_sales.index, autopct='%1.1f%%')
        ax4.set_title("Category-wise Sales")
        box4 = create_container(fig4)
        grid.addWidget(box4, 1, 1)

        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)

        grid_widget = QWidget()
        grid_widget.setLayout(grid)
        self.content_frame.addWidget(grid_widget)

    # ---------------- Trends Analysis ----------------
    def show_trends_analysis(self):
        if self.data.empty:
            QMessageBox.warning(self, "Warning", "No CSV loaded!")
            self.show_welcome_screen()
            return
        self.clear_panel()
        layout = QVBoxLayout()
        filter_layout = QHBoxLayout()
        self.agg_combo = QComboBox()
        self.agg_combo.addItems(["Daily", "Weekly", "Monthly", "Yearly"])
        self.agg_combo.currentIndexChanged.connect(self.update_trends_chart)
        self.region_combo = QComboBox()
        self.region_combo.addItem("All Regions")
        self.region_combo.addItems(sorted(self.data['Region'].unique()))
        self.region_combo.currentIndexChanged.connect(self.update_trends_chart)
        self.category_combo = QComboBox()
        self.category_combo.addItem("All Categories")
        self.category_combo.addItems(sorted(self.data['Category'].unique()))
        self.category_combo.currentIndexChanged.connect(self.update_trends_chart)

        filter_layout.addWidget(QLabel("View:"))
        filter_layout.addWidget(self.agg_combo)
        filter_layout.addWidget(QLabel("Region:"))
        filter_layout.addWidget(self.region_combo)
        filter_layout.addWidget(QLabel("Category:"))
        filter_layout.addWidget(self.category_combo)
        layout.addLayout(filter_layout)

        self.fig, self.ax = plt.subplots(figsize=(10,5))
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)

        self.insights_text = QTextEdit()
        self.insights_text.setReadOnly(True)
        self.insights_text.setFixedHeight(80)
        layout.addWidget(self.insights_text)

        container = QWidget()
        container.setLayout(layout)
        self.content_frame.addWidget(container)

        self.update_trends_chart()

    def update_trends_chart(self):
        if self.data.empty:
            return
        df = self.data.copy()
        region = self.region_combo.currentText()
        category = self.category_combo.currentText()
        if region != "All Regions":
            df = df[df['Region']==region]
        if category != "All Categories":
            df = df[df['Category']==category]

        agg = self.agg_combo.currentText()
        if agg=="Weekly":
            df = df.groupby(pd.Grouper(key='Date', freq='W'))['Sales'].sum().reset_index()
        elif agg=="Monthly":
            df = df.groupby(pd.Grouper(key='Date', freq='M'))['Sales'].sum().reset_index()
        elif agg=="Yearly":
            df = df.groupby(pd.Grouper(key='Date', freq='Y'))['Sales'].sum().reset_index()
        else:
            df = df.groupby('Date')['Sales'].sum().reset_index()

        self.ax.clear()
        self.ax.plot(df['Date'], df['Sales'], color='blue', marker='o', label='Sales')
        for i in range(1,len(df)):
            if df['Sales'][i]<df['Sales'][i-1]*0.8:
                self.ax.plot(df['Date'][i], df['Sales'][i], 'ro', markersize=10)
        self.ax.set_title("Sales Trends")
        self.ax.set_xlabel("Date")
        self.ax.set_ylabel("Sales")
        self.ax.legend()
        self.canvas.draw()
        total_sales = df['Sales'].sum()
        growth_rate = ((df['Sales'].iloc[-1]-df['Sales'].iloc[-2])/df['Sales'].iloc[-2]*100) if len(df)>1 else 0
        self.insights_text.setText(f"Total Sales: ${total_sales:,.2f}\nGrowth Rate: {growth_rate:.2f}%")

    # ---------------- Sales Forecasting ----------------
    def show_sales_forecast(self):
        if self.data.empty:
            QMessageBox.warning(self, "Warning", "No CSV loaded!")
            self.show_welcome_screen()
            return
        self.clear_panel()

        layout = QVBoxLayout()
        controls = QHBoxLayout()

        self.forecast_type = QComboBox()
        self.forecast_type.addItems(["Overall", "Region", "Product"])
        self.forecast_type.currentIndexChanged.connect(self.update_forecast_values)

        self.forecast_value = QComboBox()
        self.forecast_value.addItem("All")

        self.forecast_days = QComboBox()
        self.forecast_days.addItems(["7 Days", "30 Days"])

        btn_predict = QPushButton("Predict Sales")
        btn_predict.clicked.connect(self.run_forecast)

        controls.addWidget(QLabel("Forecast Type:"))
        controls.addWidget(self.forecast_type)
        controls.addWidget(self.forecast_value)
        controls.addWidget(QLabel("Days:"))
        controls.addWidget(self.forecast_days)
        controls.addWidget(btn_predict)

        layout.addLayout(controls)

        self.f_fig, self.f_ax = plt.subplots(figsize=(10,5))
        self.f_canvas = FigureCanvas(self.f_fig)
        layout.addWidget(self.f_canvas)

        container = QWidget()
        container.setLayout(layout)
        self.content_frame.addWidget(container)

        self.update_forecast_values()

    def update_forecast_values(self):
        if self.data.empty:
            return
        self.forecast_value.clear()
        f_type = self.forecast_type.currentText()
        if f_type == "Region":
            self.forecast_value.addItems(sorted(self.data['Region'].unique()))
        elif f_type == "Product":
            self.forecast_value.addItems(sorted(self.data['Product'].unique()))
        else:
            self.forecast_value.addItem("All")

    def run_forecast(self):
        df = self.data.copy()
        if self.forecast_type.currentText() == "Region":
            df = df[df['Region'] == self.forecast_value.currentText()]
        elif self.forecast_type.currentText() == "Product":
            df = df[df['Product'] == self.forecast_value.currentText()]
        df = df.groupby('Date')['Sales'].sum().reset_index()
        df['Day'] = (df['Date'] - df['Date'].min()).dt.days

        X = df[['Day']]
        y = df['Sales']
        model = LinearRegression()
        model.fit(X, y)

        days = 7 if self.forecast_days.currentText() == "7 Days" else 30
        last_day = df['Day'].max()
        future_days = np.array([last_day + i for i in range(1, days+1)]).reshape(-1,1)
        future_sales = model.predict(future_days)

        self.f_ax.clear()
        self.f_ax.plot(df['Date'], df['Sales'], color='blue', marker='o', label="Actual Sales")
        self.f_ax.plot(df['Date'], model.predict(X), color='green', linestyle='--', label="Trend Line")
        future_dates = [df['Date'].max() + pd.Timedelta(days=i) for i in range(1, days+1)]
        self.f_ax.plot(future_dates, future_sales, color='red', linestyle='--', marker='o', label="Forecast")
        self.f_ax.fill_between(future_dates, future_sales*0.95, future_sales*1.05, color='red', alpha=0.2)
        self.f_ax.set_title("Sales Forecast (Linear Regression)")
        self.f_ax.set_xlabel("Date")
        self.f_ax.set_ylabel("Sales")
        self.f_ax.legend()
        self.f_canvas.draw()

    # ---------------- Product Recommendation & Table ----------------
    def show_product_recommendation(self):
        if self.data.empty:
            QMessageBox.warning(self, "Warning", "No CSV loaded!")
            self.show_welcome_screen()
            return
        self.clear_panel()

        product_summary = self.data.groupby('Product').agg({
            'Sales': 'sum',
            'Units': 'sum',
            'Stock': 'mean'
        }).reset_index()
        avg_sales = product_summary['Sales'].mean()
        avg_stock = product_summary['Stock'].mean()

        def recommend(row):
            if row['Sales'] >= avg_sales and row['Stock'] < avg_stock:
                return "Restock"
            elif row['Sales'] < avg_sales and row['Stock'] >= avg_stock:
                return "Promote"
            elif row['Sales'] >= avg_sales and row['Stock'] >= avg_stock:
                return "Healthy"
            else:
                return "At Risk"

        product_summary['Recommendation'] = product_summary.apply(recommend, axis=1)

        main_layout = QVBoxLayout()
        filter_layout = QHBoxLayout()
        filters = ["All", "Restock", "Promote", "Healthy", "At Risk"]
        buttons = {}
        for f in filters:
            btn = QPushButton(f)
            btn.setFixedHeight(35)
            filter_layout.addWidget(btn)
            buttons[f] = btn
        main_layout.addLayout(filter_layout)

        table = QTableWidget()
        table.setColumnCount(5)
        table.setHorizontalHeaderLabels(["Product","Total Sales","Units Sold","Stock","Recommendation"])
        table.horizontalHeader().setStretchLastSection(True)
        main_layout.addWidget(table)

        def load_table(filter_type="All"):
            filtered = product_summary if filter_type=="All" else product_summary[product_summary['Recommendation']==filter_type]
            table.setRowCount(len(filtered))
            for row, (_, r) in enumerate(filtered.iterrows()):
                table.setItem(row, 0, QTableWidgetItem(r['Product']))
                table.setItem(row, 1, QTableWidgetItem(f"{r['Sales']:.0f}"))
                table.setItem(row, 2, QTableWidgetItem(str(r['Units'])))
                table.setItem(row, 3, QTableWidgetItem(str(int(r['Stock']))))
                rec_item = QTableWidgetItem(r['Recommendation'])
                if r['Recommendation']=="Promote": rec_item.setBackground(Qt.green)
                elif r['Recommendation']=="Restock": rec_item.setBackground(Qt.yellow)
                elif r['Recommendation']=="Healthy": rec_item.setBackground(Qt.cyan)
                else: rec_item.setBackground(Qt.red)
                table.setItem(row, 4, rec_item)

        for f in filters:
            buttons[f].clicked.connect(lambda _, x=f: load_table(x))
        load_table()

        container = QWidget()
        container.setLayout(main_layout)
        self.content_frame.addWidget(container)

    # ---------------- Export Recommendations ----------------
    def export_recommendations(self):
        if self.data.empty:
            QMessageBox.warning(self, "Warning", "No CSV loaded!")
            self.show_welcome_screen()
            return
        
        product_summary = self.data.groupby('Product').agg({
            'Sales': 'sum',
            'Units': 'sum',
            'Stock': 'mean'
        }).reset_index()
        avg_sales = product_summary['Sales'].mean()
        avg_stock = product_summary['Stock'].mean()

        def recommend(row):
            if row['Sales'] >= avg_sales and row['Stock'] < avg_stock:
                return "Restock"
            elif row['Sales'] < avg_sales and row['Stock'] >= avg_stock:
                return "Promote"
            elif row['Sales'] >= avg_sales and row['Stock'] >= avg_stock:
                return "Healthy"
            else:
                return "At Risk"

        product_summary['Recommendation'] = product_summary.apply(recommend, axis=1)

        file_path, _ = QFileDialog.getSaveFileName(self, "Save Recommendations", "", "CSV Files (*.csv)")
        if file_path:
            product_summary.to_csv(file_path, index=False)
            QMessageBox.information(self, "Success", f"Recommendations saved to {file_path}")

# ---------------- Main ----------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = SalesDashboard()
    win.show()
    sys.exit(app.exec_())