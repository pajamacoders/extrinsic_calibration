# -*- coding: utf-8 -*-
from functools import partial
from PyQt5.QtCore import Qt, QRect, QPoint
from PyQt5.QtGui import QImage, QPixmap, QPalette, QPainter, QMouseEvent, QBrush, QColor
from PyQt5.QtPrintSupport import QPrintDialog, QPrinter
from PyQt5.QtWidgets import QLabel, QSizePolicy, QScrollArea, QMessageBox, QMainWindow, QMenu, QAction, \
    qApp, QFileDialog, QVBoxLayout, QHBoxLayout, QWidget, QPushButton

class Canvas(QWidget):
    def __init__(self):
        super().__init__()
        self.imageLabel = QLabel()
        self.imageLabel.setBackgroundRole(QPalette.Base)
        self.imageLabel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.imageLabel.setScaledContents(True)
        # self.imageLabel.mousePressEvent = partial(self.getTopLeftPosition, self.imageLabel)
        # self.imageLabel.mouseMoveEvent = partial(self.mouseMoveEvent, self.imageLabel)
        # self.imageLabel.mouseReleaseEvent = partial(self.getBottomRightPosition, self.imageLabel)
        # self.imageLabel.paintEvent = self.paintEvent
        self.topleft = QPoint()
        self.bottomright = QPoint()
        self.pixmap = QPixmap()
        self._painter = QPainter()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.WheelFocus)
        
        # add mouse event
      
        
        # self.scrollArea = QScrollArea()
        # self.scrollArea.setBackgroundRole(QPalette.Dark)
        # self.scrollArea.setWidget(self.imageLabel)
        # self.scrollArea.setVisible(False)
        
    def mousePressEvent(self, e: QMouseEvent):
         if e.button() == Qt.LeftButton:
            self.topleft = e.pos()
            print(self.topleft)
            self.update()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        self.bottomright = e.pos()
        print(self.bottomright)
        
        self.update()

    def mouseReleaseEvent(self, e: QMouseEvent):
         if e.button() == Qt.LeftButton:
            self.bottomright = e.pos()
            print(self.bottomright)
            self.update()


    def paintEvent(self,  e):
        pass
        # if not self.pixmap:
        #     return super(Canvas, self).paintEvent(e)

        # p = self._painter
        # p.begin(self.pixmap)
        # p.setRenderHint(QPainter.Antialiasing)
        # p.setRenderHint(QPainter.HighQualityAntialiasing)
        # p.setRenderHint(QPainter.SmoothPixmapTransform)

        # # p.scale(self.scale, self.scale)
        # # p.translate(self.offsetToCenter())
        # self.drawRect(p)
        # #p.drawPixmap(0, 0, self.pixmap)
        # p.end()
       
    def drawRect(self, qp):
        col = QColor(0, 0, 0)
        col.setNamedColor('#d4d4d4')
        qp.setPen(col)
        qp.setBrush(QColor(200, 0, 0))
        qp.drawRect(QRect(self.topleft, self.bottomright))


    def loadPixmap(self, pixmap):
        self.pixmap = pixmap
        self.imageLabel.setPixmap(self.pixmap)
        self.update()
