from PyQt5.QtCore import Qt,pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPalette, QPainter,QIntValidator
from PyQt5.QtPrintSupport import QPrintDialog, QPrinter
from PyQt5.QtWidgets import QLabel, QSizePolicy, QScrollArea, QMessageBox, QMainWindow, QMenu, QAction, \
    qApp, QFileDialog, QHBoxLayout, QVBoxLayout, QSlider, QWidget, QDockWidget, QRadioButton, QPushButton, QLineEdit
import os
import numpy as np
import json
from viewer import QtImageViewer
from main import findCorners_v2
class QImageViewer(QMainWindow):
    
    def __init__(self):
        super().__init__()

        self.printer = QPrinter()
        self.scaleFactor = 0.0
        self.widget = QWidget()
        hlayout = QHBoxLayout()
        self.cls = QRadioButton('close')
        self.far = QRadioButton('far')
        self.btn1 = QPushButton('findconer')
        self.btn1.clicked.connect(self.findCorner)
        self.btn2 = QPushButton('solve')
        self.btn2.clicked.connect(self.solvePnp)
        # self.angle = QLineEdit()
        # self.angle.returnPressed.connect(self.updateAngle)
        self.angle_slider = QSlider(Qt.Horizontal)
        self.angle_slider.setRange(-180, 180)
        self.angle_slider.setValue(0)
        self.angle_slider.setSingleStep(1)
        self.angle_slider.valueChanged[int].connect(self.updateAngle)
        hlayout.addWidget(self.cls)
        hlayout.addWidget(self.far)
        hlayout.addWidget(self.btn1)
        hlayout.addWidget(self.btn2)
        hlayout.addWidget(self.angle_slider)

        hlayout2 = QHBoxLayout()
        label = QLineEdit()
        label.setText('Lower thresh')
        label.setEnabled(False)
        label.setFixedWidth(120)
        hlayout2.addWidget(label)
        self.lower_thresh = QSlider(Qt.Horizontal)
        self.lower_thresh.setRange(0,100)
        self.lower_thresh.setSingleStep(1)
        self.lower_thresh.valueChanged[int].connect(self.setLowerThreshold)
        hlayout2.addWidget(self.lower_thresh)
        label2 = QLineEdit()
        label2.setText('Upper thresh')
        label2.setEnabled(False)
        label2.setFixedWidth(120)
        hlayout2.addWidget(label2)
        self.upper_thresh = QSlider(Qt.Horizontal)
        self.upper_thresh.setRange(101,255)
        self.upper_thresh.setSingleStep(1)
        self.upper_thresh.valueChanged[int].connect(self.setUpperThreshold)
        hlayout2.addWidget(self.upper_thresh)

        hlayout3 = QHBoxLayout()
        btn3 = QPushButton('setWorld')
        btn3.setFixedWidth(100)
        btn3.clicked.connect(self.setWorldPoints)
        onlyInt = QIntValidator()
        self.wrd_x = QLineEdit()
        self.wrd_x.setValidator(onlyInt)
        self.wrd_x.setFixedWidth(100)
        self.wrd_y = QLineEdit()
        self.wrd_y.setValidator(onlyInt)
        self.wrd_y.setFixedWidth(100)
        self.wrd_z = QLineEdit()
        self.wrd_z.setValidator(onlyInt)
        self.wrd_z.setFixedWidth(100)
        hlayout3.addWidget(btn3)
        hlayout3.addWidget(self.wrd_x)
        hlayout3.addWidget(self.wrd_y)
        hlayout3.addWidget(self.wrd_z)
        vlayout = QVBoxLayout()
        vlayout.addLayout(hlayout)
        vlayout.addLayout(hlayout2)
        vlayout.addLayout(hlayout3)

        self.widget.setLayout(vlayout)
        dock = QDockWidget()
        dock.setWidget(self.widget)

        self.view = QtImageViewer()

        self.addDockWidget(Qt.TopDockWidgetArea, dock)
        self.setCentralWidget(self.view)
        
        self.lower_threshold = 50
        self.upper_threshold = 120
        self.createActions()
        self.createMenus()

        self.setWindowTitle("Image Viewer")
        self.resize(800, 600)

    def findCorner(self):
        if self.cls.isChecked():
            self.view.calib.cls_img = self.view.calib.getImage().copy()
            img_corners = self.view.calib.findcorner(4,6, self.lower_threshold, self.upper_threshold, vis=True, ptn_type='close')
            if img_corners is not None:
                self.view.calib.setImagePoints(img_corners,'close')
                self.view.calib.cls_top_left = np.array(self.view.calib.topleft)
            
        elif self.far.isChecked():
            self.view.calib.far_img = self.view.calib.getImage().copy()
            img_corners = self.view.calib.findcorner(4,6, self.lower_threshold, self.upper_threshold, vis=True, ptn_type='far')
            if img_corners is not None:
                self.view.calib.setImagePoints(img_corners,'far')
                self.view.calib.far_top_left = np.array(self.view.calib.topleft)
        else:
            pass

    def solvePnp(self):

        options = QFileDialog.Options()
        fileName, _ = QFileDialog.getOpenFileName(self, 'QFileDialog.getOpenFileName()', '',
                                              'Images (*.calib *.json)', options=options)
        with open(fileName, 'r') as f:
            cam = json.load(f)
        k = np.array(cam['k'],dtype=np.float32).reshape(3,3)
        distCoef = np.array(cam['distCoeff'],dtype=np.float32)
        res = self.view.calib.compute_extrinsic(k, distCoef)
        if res:
            self.view.calib.get_translation()
            self.view.calib.display(k, distCoef)
            new_filename = 'ext_'+os.path.basename(fileName)
            # val = input('save?(yes:y, no:n')
            self.view.calib.output_result(cam, new_filename)

        # cls_pts = self.view.calib.cls_img_pts
        # cls_img = self.view.calib.cls_img
        # far_pts = self.view.calib.far_img_pts
        # far_img = self.view.calib.far_img
        # self.view.calib.drawPoints(cls_pts, cls_img, 'cls')
        # self.view.calib.drawPoints(far_pts, far_img, 'far')

    def reset(self):
        if self.cls.isChecked():
            self.view.reset('close')
        elif self.far.isChecked():
            self.view.reset('far')
        else:
            pass
    def setWorldPoints(self):
        x = int(self.wrd_x.text())
        y = int(self.wrd_y.text())
        z = int(self.wrd_z.text())
        if self.cls.isChecked():
            self.view.calib.setWorldPoints(x,y,z, 'close')
        else:
            self.view.calib.setWorldPoints(x,y,z, 'far')

    def setLowerThreshold(self, value:int):
        self.lower_threshold = value
        self.angle_slider.valueChanged[int].emit(self.angle_slider.value())

    def setUpperThreshold(self, value:int):
        self.upper_threshold = value
        self.angle_slider.valueChanged[int].emit(self.angle_slider.value())

    def updateAngle(self, angle):
        # angle = self.angle.text()
        # if angle.lstrip('-').isnumeric():
        #     degree = float(angle)
        self.angle = angle
        print(angle)
        # self.view.calib.correctHorizontalImage(self.angle, self.lower_threshold, self.upper_threshold)
        self.view.updateTransform(angle)

    def open(self):
        options = QFileDialog.Options()
        fileName, _ = QFileDialog.getOpenFileName(self, 'QFileDialog.getOpenFileName()', '',
                                                  'Images (*.png *.jpeg *.jpg *.bmp *.gif)', options=options)
        if fileName:
            image = QImage(fileName)
            if image.isNull():
                QMessageBox.information(self, "Image Viewer", "Cannot load %s." % fileName)
                return
            qpixmap = QPixmap.fromImage(image)
            self.view.setImage(qpixmap)
            self.scaleFactor = 1.0



    def about(self):
        QMessageBox.about(self, "About Image Viewer",
                          "<p>The <b>Image Viewer</b> example shows how to combine "
                          "QLabel and QScrollArea to display an image. QLabel is "
                          "typically used for displaying text, but it can also display "
                          "an image. QScrollArea provides a scrolling view around "
                          "another widget. If the child widget exceeds the size of the "
                          "frame, QScrollArea automatically provides scroll bars.</p>"
                          "<p>The example demonstrates how QLabel's ability to scale "
                          "its contents (QLabel.scaledContents), and QScrollArea's "
                          "ability to automatically resize its contents "
                          "(QScrollArea.widgetResizable), can be used to implement "
                          "zooming and scaling features.</p>"
                          "<p>In addition the example shows how to use QPainter to "
                          "print an image.</p>")

    def createActions(self):
        self.openAct = QAction("&Open...", self, shortcut="Ctrl+O", triggered=self.open)
        self.exitAct = QAction("E&xit", self, shortcut="Ctrl+Q", triggered=self.close)
        self.aboutAct = QAction("&About", self, triggered=self.about)
        self.aboutQtAct = QAction("About &Qt", self, triggered=qApp.aboutQt)
        self.resetImgAct = QAction("resetImg", self, triggered=self.reset)

    def createMenus(self):
        self.fileMenu = QMenu("&File", self)
        self.fileMenu.addAction(self.openAct)

        self.fileMenu.addSeparator()
        self.fileMenu.addAction(self.exitAct)

        self.viewMenu = QMenu("&View", self)
        self.viewMenu.addAction(self.resetImgAct)
        self.viewMenu.addSeparator()

        self.helpMenu = QMenu("&Help", self)
        self.helpMenu.addAction(self.aboutAct)
        self.helpMenu.addAction(self.aboutQtAct)

        self.menuBar().addMenu(self.fileMenu)
        self.menuBar().addMenu(self.viewMenu)
        self.menuBar().addMenu(self.helpMenu)

    


if __name__ == '__main__':
    import sys
    from PyQt5.QtWidgets import QApplication

    app = QApplication(sys.argv)
    imageViewer = QImageViewer()
    imageViewer.show()
    sys.exit(app.exec_())
    