from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap, QPalette, QPainter
from PyQt5.QtPrintSupport import QPrintDialog, QPrinter
from PyQt5.QtWidgets import QLabel, QSizePolicy, QScrollArea, QMessageBox, QMainWindow, QMenu, QAction, \
    qApp, QFileDialog, QHBoxLayout, QVBoxLayout, QSlider, QWidget, QDockWidget, QRadioButton, QPushButton, QLineEdit

from viewer import QtImageViewer
class QImageViewer(QMainWindow):
    def __init__(self):
        super().__init__()

        self.printer = QPrinter()
        self.scaleFactor = 0.0
        self.widget = QWidget()
        hlayout = QHBoxLayout()
        self.cls = QRadioButton('close')
        self.far = QRadioButton('far')
        self.btn1 = QPushButton('do')
        self.btn2 = QPushButton('fit')
        self.angle = QLineEdit()
        self.angle.returnPressed.connect(self.updateAngle)
        hlayout.addWidget(self.cls)
        hlayout.addWidget(self.far)
        hlayout.addWidget(self.btn1)
        hlayout.addWidget(self.btn2)
        hlayout.addWidget(self.angle)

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
        vlayout = QVBoxLayout()
        vlayout.addLayout(hlayout)
        vlayout.addLayout(hlayout2)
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

    def setLowerThreshold(self, value:int):
        self.lower_threshold = value

    def setUpperThreshold(self, value:int):
        self.upper_threshold = value

    def updateAngle(self):
        angle = self.angle.text()
        if angle.lstrip('-').isnumeric():
            degree = float(angle)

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

    def createMenus(self):
        self.fileMenu = QMenu("&File", self)
        self.fileMenu.addAction(self.openAct)

        self.fileMenu.addSeparator()
        self.fileMenu.addAction(self.exitAct)

        self.viewMenu = QMenu("&View", self)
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